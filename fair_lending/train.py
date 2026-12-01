"""Run model comparison, held-out evaluation, interpretation, and a bias audit.

Usage: python -m fair_lending.train --data /path/to/ny_hmda_2015.csv
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from fair_lending.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, LENDER_FEATURES, load_study, resolve_data_path, resolve_temporal_path
from fair_lending.fairness import audit_groups, classification_metrics
from fair_lending.modeling import make_candidates


def split_indices(target, seed):
    """60% train, 20% validation, 20% test, with fixed stratification."""
    positions = np.arange(len(target))
    development, test = train_test_split(positions, test_size=0.2, stratify=target, random_state=seed)
    train, validation = train_test_split(
        development, test_size=0.25, stratify=target.iloc[development], random_state=seed,
    )
    return train, validation, test


def choose_threshold(target, probabilities):
    """Choose one group-blind threshold using validation balanced accuracy."""
    target = np.asarray(target)
    probabilities = np.asarray(probabilities)
    candidates = np.linspace(0.01, 0.99, 99)
    approved = probabilities[target == 1]
    denied = probabilities[target == 0]
    if not len(approved) or not len(denied):
        raise ValueError("Threshold selection requires both historical outcomes")
    scores = [0.5 * ((approved >= value).mean() + (denied < value).mean()) for value in candidates]
    best = np.flatnonzero(np.isclose(scores, max(scores)))
    return float(candidates[min(best, key=lambda index: abs(candidates[index] - 0.5))])


def save_json(path, content):
    Path(path).write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_temporal_dataset(training_metadata, external_metadata):
    if external_metadata["csv_sha256"] == training_metadata["csv_sha256"]:
        raise ValueError("Temporal evaluation must use a separate dataset")
    if training_metadata.get("years") != [2015] or external_metadata.get("years") != [2016]:
        raise ValueError("This frozen study requires 2015 training data and independently verified 2016 evaluation data")
    if training_metadata.get("states") != ["NY"] or external_metadata.get("states") != ["NY"]:
        raise ValueError("This study requires independently verified New York records in both years")


def make_figures(output, comparison, target, probabilities, metrics, group_table, importance, evaluation_label="2015 historical holdout (previously reviewed)"):
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 120})
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    RocCurveDisplay.from_predictions(target, probabilities, ax=axes[0], name="Selected model")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    axes[0].legend(loc="lower right")
    PrecisionRecallDisplay.from_predictions(target, probabilities, ax=axes[1], name="Approval")
    axes[1].axhline(np.mean(target), linestyle="--", color="gray", label="Approval prevalence")
    axes[1].legend(loc="lower left")
    figure.suptitle(evaluation_label + " performance")
    figure.tight_layout()
    figure.savefig(figures / "test_performance.png", bbox_inches="tight")
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(np.array(metrics["confusion_matrix"]), display_labels=["Denied", "Approved"]).plot(
        ax=axis, cmap="Blues", colorbar=False, values_format="d",
    )
    axis.set_title(f"{evaluation_label}\nThreshold {metrics['threshold']:.2f}")
    figure.tight_layout()
    figure.savefig(figures / "confusion_matrix.png", bbox_inches="tight")
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(8, 4))
    ordered = comparison.sort_values("validation_roc_auc")
    axis.barh(ordered["model"], ordered["validation_roc_auc"], color="#226b8e")
    axis.set(xlabel="Validation ROC-AUC", xlim=(0, 1), title="Model comparison (validation set)")
    figure.tight_layout()
    figure.savefig(figures / "model_comparison.png", bbox_inches="tight")
    plt.close(figure)
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    for axis, attribute in zip(axes.ravel(), group_table["attribute"].unique()):
        table = group_table[(group_table["attribute"] == attribute) & group_table["eligible_for_dp"]]
        if attribute == "income_band":
            order = ["Under $50k", "$50k–$100k", "$100k–$200k", "$200k or more"]
            table = table.set_index("group").reindex([group for group in order if group in set(table["group"])]).reset_index()
        positions = np.arange(len(table))
        axis.barh(positions - 0.18, table["predicted_approval_rate"], height=0.35, label="Predicted approval rate")
        axis.barh(positions + 0.18, table["denial_recall"], height=0.35, label="Recall of historical denials")
        labels = table["group"].str.replace("$", r"\$", regex=False)
        axis.set(yticks=positions, yticklabels=labels, xlim=(0, 1), title=attribute.replace("_", " ").title())
        axis.invert_yaxis()
        axis.legend(fontsize=7, loc="lower right")
    figure.suptitle(evaluation_label + ": group rates (known groups, n ≥ 100)")
    figure.tight_layout()
    figure.savefig(figures / "fairness_groups.png", bbox_inches="tight")
    plt.close(figure)
    top = importance.head(12).sort_values("importance_mean")
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#226b8e")
    axis.set(xlabel="Decrease in validation ROC-AUC when shuffled", title="Permutation importance (association, not causation)")
    figure.tight_layout()
    figure.savefig(figures / "feature_importance.png", bbox_inches="tight")
    plt.close(figure)


def format_value(value):
    return "Not estimable" if value is None or pd.isna(value) else f"{value:.3f}"


def write_report(output, result, comparison, importance, fairness):
    """Write the handoff from recorded results, keeping evaluation vintages explicit."""
    temporal = result.get("temporal_evaluation")
    primary = temporal["metrics"] if temporal else result["test_metrics"]
    primary_fairness = temporal["fairness_summary"] if temporal else fairness
    label = "Independent 2016 temporal evaluation" if temporal else "2015 reused historical holdout"
    prefix = "temporal/figures" if temporal else "figures"
    data = result["dataset"]
    model_rows = "\n".join(
        f"| {row['model']} | {format_value(row['cv_roc_auc'])} | {row['validation_roc_auc']:.3f} | "
        f"{row['validation_balanced_accuracy']:.3f} | {row['validation_threshold']:.2f} |"
        for row in comparison.to_dict("records")
    )
    fair_rows = "\n".join(
        f"| {name} | {format_value(values['demographic_parity_difference'])} | "
        f"{format_value(values['demographic_parity_ratio'])} | {format_value(values['equalized_odds_difference'])} | "
        f"{values['eligible_dp_groups']} / {values['eligible_eo_groups']} |"
        for name, values in primary_fairness.items()
    )
    metric_rows = "\n".join(f"| {key} | {primary[key]:.4f} |" for key in [
        "roc_auc", "accuracy", "balanced_accuracy", "macro_f1", "approval_precision", "approval_recall", "denial_precision", "denial_recall",
    ])
    temporal_text = "Independent temporal evaluation was skipped; the AUC target is not established by this run."
    if temporal:
        external = temporal["dataset"]
        temporal_text = (
            f"The official CFPB New York 2016 archive contains {external['raw_rows']:,} rows. "
            f"The same target definition retains {external['study_rows']:,} decisions. "
            "The pipeline freezes the 2015-trained model and validation-selected threshold before loading 2016 labels. "
            "No 2016 outcomes participate in feature choice, tuning, model selection, or threshold selection. "
            f"CSV SHA-256: `{external['csv_sha256']}`. "
            "`temporal_metrics.json` reports performance separately for seen and unseen lenders. "
            "The test becomes a reviewed evaluation after this release; later model changes require another independent test."
        )
    segments_text = ""
    if temporal:
        segments = temporal["lender_segments"]
        segments_text = (
            "\n\n### Seen and unseen lenders\n\n"
            "| 2016 lender segment | Rows | ROC-AUC |\n|---|---:|---:|\n"
            + "\n".join(f"| {name} | {value['rows']:,} | {value['metrics']['roc_auc']:.3f} |"
                          for name, value in segments.items() if value["metrics"])
            + "\n\nThe unseen-lender AUC is substantially lower. Meeting the aggregate target does not establish "
              "reliable prediction for new institutions. The fallback remains the frozen training prior; "
              "no 2016 outcomes were used to repair or retune it."
        )
    report = f"""# Mortgage Approval & Denial Prediction: Results and Bias Audit

This research predicts historical institutional decisions. Historical approval does not establish creditworthiness or a deserved outcome.

## Executive findings

- Selected model: **{result['selected_model']}**, ranked by 2015 validation ROC-AUC.
- **{label}: ROC-AUC {primary['roc_auc']:.3f}**, balanced accuracy {primary['balanced_accuracy']:.1%}, denial recall {primary['denial_recall']:.1%}.
- Project AUC target ≥0.80: **{'met' if result['auc_target_met'] else 'not established'}**, evaluated using **{result['auc_target_evaluation']}**.
- One global threshold, **{primary['threshold']:.2f}**, comes from 2015 validation balanced accuracy. It stays unchanged for 2016.
- Demographic disparities remain visible. Class balancing does not establish demographic fairness.

## Data and target

Training source: [Kaggle NY HMDA 2015](https://www.kaggle.com/datasets/jboysen/ny-home-mortgage). Source rows: {data['raw_rows']:,}. Standard application decisions: {data['study_rows']:,}, including {data['approved_rows']:,} approvals and {data['denied_rows']:,} denials. Approved = action 1/2, denied = action 3. All other actions, including preapproval-only records, are excluded. Training CSV SHA-256: `{data['csv_sha256']}`.

{temporal_text}

## Modeling and leakage controls

An explicit allowlist excludes purchaser type, HOEPA status, denial reasons, rate spread, edit status, action labels, and applicant/co-applicant race, sex, and ethnicity. Inputs include financial, application, geographic, and census context plus lender identity, which is known when submitting an application. Lender keys combine reporting agency with `respondent_id` and preserve leading zeros.

The lender encoder cross-fits training rows in five folds. Each training row's encoded value comes from other folds. Validation, test, inference, and unknown lenders use only fitted training information; unknown lenders receive the training outcome prior. The complete preprocessing/encoder/classifier pipeline participates in each outer CV fold. This adds a legitimate lender-policy signal, but can also reproduce historical institutional bias. It does not guarantee generalization to unseen institutions.

Continuous inputs receive training-fitted median imputation. One-hot models additionally apply log1p and scaling. Nominal numeric codes are categorical. Histogram boosting uses native categories plus the cross-fitted numerical lender encoding. Loan-to-income is loan amount divided by annual income, not verified debt-to-income.

The 2015 split is stratified 60/20/20 with seed {result['seed']}: {result['splits']['train']:,} training, {result['splits']['validation']:,} validation, and {result['splits']['test']:,} historical holdout records. Training-only search uses {result['cv_folds']} folds, {result['tuning_rows']:,} training rows, and up to {result['search_iterations']} configurations per model. Chosen configurations are refitted on all training rows. Validation ROC-AUC selects the model; validation balanced accuracy selects the group-blind threshold.

## Model comparison on 2015 validation

| Model | Training CV AUC | Validation AUC | Validation balanced accuracy | Threshold |
|---|---:|---:|---:|---:|
{model_rows}

CV uses a smaller training sample than final refitting. Thresholds differ by candidate. Only the selected model and dummy are evaluated on the 2015 historical holdout. That holdout was already reviewed in version 1, so version 2 reports it for comparison rather than claiming a fresh independent test. The v1 result without lender identity was AUC 0.773; its original metadata is preserved under `history/v1/`.

![Validation comparison](figures/model_comparison.png)

## {label}

| Metric | Selected model |
|---|---:|
{metric_rows}
{segments_text}

![Evaluation ROC and precision-recall]({prefix}/test_performance.png)

![Confusion matrix]({prefix}/confusion_matrix.png)

## Bias audit for {label.lower()}

Positive label = historical approval. Demographic parity difference is the maximum minus minimum predicted approval rate. The ratio is minimum divided by maximum. Equalized-odds difference is the larger approval TPR or FPR gap. Smaller differences and ratios closer to one indicate closer rates, not proof of fairness.

| Attribute | Approval-rate gap | Approval-rate ratio | Equalized-odds gap | Eligible DP / EO groups |
|---|---:|---:|---:|---:|
{fair_rows}

Parity summaries include known groups with at least 100 rows. Equalized-odds summaries additionally require at least 20 approvals and 20 denials. Unknown/not-applicable and small groups remain in detail tables with explicit eligibility flags; undefined rates stay missing. Income bands use fixed $50k/$100k/$200k boundaries. Race uses the primary reported race and incompletely represents multiracial applicants.

![Group rates]({prefix}/fairness_groups.png)

These are aggregate descriptive comparisons without confidence intervals or causal identification. Geographic, income, census, and lender inputs can act as demographic proxies. Review both incorrect historical denials and approvals. Do not equate historical labels with deserved lending decisions.

## Interpretation

Validation permutation importance uses up to 2,000 rows and three shuffles. Top features: {', '.join('`' + name + '`' for name in importance.head(5)['feature'])}. Correlated inputs can share or mask importance. Standard deviations across shuffles are not confidence intervals. Associations do not establish causal drivers.

![Validation feature importance](figures/feature_importance.png)

## Limitations and recommendations

1. Both years cover New York and are old. One separate-year evaluation does not establish present-day, nationwide, or arbitrary unseen-lender performance.
2. HMDA lacks credit scores, verified debt-to-income, loan-to-value, and other important underwriting factors. Historical labels can encode institutional bias.
3. Model and threshold selection use 2015 validation. The reused 2015 holdout is exploratory in version 2. The frozen 2016 evaluation provides separate-year evidence and must not become an iterative tuning target.
4. Scores are not guaranteed calibrated probabilities. A threshold that optimizes balanced accuracy need not match stakeholder costs or demographic parity.
5. Lender identity improves prediction of historical behavior but can increase reliance on institutional disparities. Audit group error rates and test unseen-lender segments before considering broader use.
6. The repository supplies a research model, audit, reproducible commands, and presentation. Operational lending decisions, adverse-action explanations, and live monitoring remain outside scope.

## Reproduce and hand off

Run `python -m fair_lending.train`. It downloads/caches 2015 training and separate 2016 evaluation data. Supply `--data` and `--temporal-data` for local CSV files. `--skip-temporal` supports smoke runs but does not establish the AUC target. The saved `artifacts/model.joblib` contains the exact tested preprocessing, classifier, threshold, and metadata. Data/model artifacts are ignored by Git. See README for inference, tests, and project-board handoff.

Sources: [CFPB historical data](https://www.consumerfinance.gov/data-research/hmda/historic-data/), [HMDA code sheet](https://files.consumerfinance.gov/hmda-historic-data-dictionaries/lar_record_codes.pdf), [scikit-learn TargetEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html).
"""
    (output / "final_report.md").write_text(report, encoding="utf-8")
    (output / "model_card.md").write_text(
        f"# Model Card\n\nModel: **{result['selected_model']}**. Positive class: historical approval.\n\n"
        f"Evaluation: **{label}**; AUC **{primary['roc_auc']:.3f}**, denial recall **{primary['denial_recall']:.3f}**, threshold **{primary['threshold']:.2f}**.\n\n"
        "Intended use: education, research, and descriptive auditing of historical New York lending decisions. "
        "Inputs include lender identity encoded with training-only cross-fitting. Unknown lenders use the training prior. "
        "Race, sex, and ethnicity remain outside predictive inputs; location and lender can still act as proxies.\n\n"
        "Limitations: old single-state data, missing underwriting factors, historically biased labels, limited unseen-lender evidence, "
        "and no causal or probability-calibration guarantees. The 2015 holdout was previously reviewed. "
        "The 2016 evaluation follows frozen model selection; future development needs new independent evaluation.\n\n"
        "Read [the full audit](final_report.md), `temporal_metrics.json`, and group detail tables. "
        "Automated lending, creditworthiness assessment, and individual eligibility advice are outside scope.\n", encoding="utf-8",
    )
    (output / "presentation.md").write_text(
        f"# Mortgage Approval & Denial Prediction\n\n"
        "The complete [editable PowerPoint](presentation/Fair_Lending_Final_Presentation.pptx), [PDF](presentation/Fair_Lending_Final_Presentation.pdf), and [speaker notes](presentation/speaker_notes.md) are ready for team review and delivery.\n\n"
        f"Primary evaluation: {label}, AUC {primary['roc_auc']:.3f}.\n\n"
        "See [final_report.md](final_report.md) for all metrics, fairness findings, and limitations.\n", encoding="utf-8",
    )
    if temporal:
        unseen = temporal["lender_segments"]["unseen_lenders"]
        if unseen["metrics"]:
            with (output / "model_card.md").open("a", encoding="utf-8") as card:
                card.write(f"\n**Observed unseen-lender limitation:** ROC-AUC {unseen['metrics']['roc_auc']:.3f} "
                           f"on {unseen['rows']:,} 2016 records. Aggregate target attainment does not establish "
                           "reliable generalization to new institutions.\n")


def run(args):
    started = time.monotonic()
    output, artifacts = Path(args.output_dir), Path(args.artifact_dir)
    output.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    csv_path = resolve_data_path(args.data)
    features, target, groups, metadata = load_study(csv_path)
    if args.sample_rows and args.sample_rows < len(target):
        selected, _ = train_test_split(np.arange(len(target)), train_size=args.sample_rows,
                                       stratify=target, random_state=args.seed)
        features, target, groups = features.iloc[selected], target.iloc[selected], groups.iloc[selected]
    if target.value_counts().min() < 25:
        raise ValueError("At least 25 records of each outcome are needed for stratified evaluation")
    train, validation, test = split_indices(target, args.seed)
    x_train, y_train = features.iloc[train], target.iloc[train]
    x_validation, y_validation = features.iloc[validation], target.iloc[validation]
    tuning = np.arange(len(train))
    if len(tuning) > args.tuning_rows:
        tuning, _ = train_test_split(tuning, train_size=args.tuning_rows, stratify=y_train, random_state=args.seed)
    folds = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    comparison_rows, trained = [], {}
    for name, (pipeline, parameters) in make_candidates(args.seed).items():
        print(f"Training {name} ({len(tuning):,} tuning rows; {len(train):,} full training rows)...", flush=True)
        cv_score, best_parameters = None, {}
        if parameters:
            search = RandomizedSearchCV(
                pipeline, parameters, n_iter=min(args.search_iterations, int(np.prod([len(values) for values in parameters.values()]))),
                scoring="roc_auc", cv=folds, random_state=args.seed, n_jobs=args.jobs,
                error_score="raise", refit=False,
            )
            search.fit(x_train.iloc[tuning], y_train.iloc[tuning])
            cv_score, best_parameters = float(search.best_score_), search.best_params_
            pd.DataFrame(search.cv_results_).to_csv(output / f"cv_{name}.csv", index=False)
        fitted = clone(pipeline).set_params(**best_parameters).fit(x_train, y_train)
        validation_probabilities = fitted.predict_proba(x_validation)[:, 1]
        threshold = choose_threshold(y_validation, validation_probabilities) if name != "dummy" else 0.5
        metrics = classification_metrics(y_validation, validation_probabilities, threshold)
        comparison_rows.append({
            "model": name, "cv_roc_auc": cv_score,
            **{f"validation_{key}": value for key, value in metrics.items() if key != "confusion_matrix"},
            "parameters": json.dumps(best_parameters, sort_keys=True),
        })
        trained[name] = (fitted, threshold, best_parameters)
        print(f"  validation AUC={metrics['roc_auc']:.4f}; threshold={threshold:.2f}", flush=True)
    comparison = pd.DataFrame(comparison_rows).sort_values("validation_roc_auc", ascending=False)
    comparison.to_csv(output / "model_comparison.csv", index=False)
    selected_name = comparison.loc[comparison["model"] != "dummy", "model"].iloc[0]
    model, threshold, selected_parameters = trained[selected_name]
    # Do not inspect the test split until all model/threshold choices are final.
    print(f"Evaluating selected model {selected_name} on the previously reviewed 2015 holdout...", flush=True)
    probabilities = model.predict_proba(features.iloc[test])[:, 1]
    test_metrics = classification_metrics(target.iloc[test], probabilities, threshold)
    dummy_probabilities = trained["dummy"][0].predict_proba(features.iloc[test])[:, 1]
    dummy_metrics = classification_metrics(target.iloc[test], dummy_probabilities, 0.5)
    group_table, fairness = audit_groups(target.iloc[test], probabilities, groups.iloc[test], threshold)
    group_table.to_csv(output / "fairness_by_group.csv", index=False)
    save_json(output / "fairness_summary.json", fairness)
    interpretation = x_validation.sample(n=min(2000, len(x_validation)), random_state=args.seed)
    importance_result = permutation_importance(
        model, interpretation, y_validation.loc[interpretation.index], scoring="roc_auc",
        n_repeats=3, random_state=args.seed, n_jobs=args.jobs,
    )
    importance = pd.DataFrame({
        "feature": FEATURES, "importance_mean": importance_result.importances_mean,
        "importance_std": importance_result.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(output / "feature_importance.csv", index=False)
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
        "dataset": metadata, "used_rows": int(len(target)), "cv_folds": args.cv_folds,
        "tuning_rows": int(len(tuning)), "search_iterations": args.search_iterations,
        "splits": {"train": len(train), "validation": len(validation), "test": len(test)},
        "split_index_hashes": {name: hashlib.sha256(features.iloc[positions].index.to_numpy(dtype="int64").tobytes()).hexdigest()
                               for name, positions in [("train", train), ("validation", validation), ("test", test)]},
        "selected_model": selected_name, "selected_parameters": selected_parameters,
        "numeric_features": NUMERIC_FEATURES, "categorical_features": CATEGORICAL_FEATURES,
        "lender_features": LENDER_FEATURES,
        "lender_encoding": "Five-fold training cross-fitted TargetEncoder; unseen-lender training prior",
        "frozen_model_hash": joblib.hash(model),
        "selection_metric": "validation ROC-AUC", "threshold_metric": "validation balanced accuracy",
        "test_metrics": test_metrics, "dummy_test_metrics": dummy_metrics,
        "test_status": "2015 holdout reviewed in v1; reused for comparison, not a fresh independent test",
        "auc_target": 0.80, "auc_target_met": False,
        "auc_target_evaluation": "Not independently evaluated in this run",
        "versions": {name: version(name) for name in ["numpy", "pandas", "scikit-learn", "scipy", "joblib", "matplotlib"]},
        "python_version": platform.python_version(), "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    # Freeze the model and threshold before loading the separate year's labels.
    if not getattr(args, "skip_temporal", False):
        print("Loading the independent 2016 temporal evaluation after model selection...", flush=True)
        temporal_path = resolve_temporal_path(getattr(args, "temporal_data", None))
        external_x, external_y, external_groups, external_metadata = load_study(
            temporal_path, source_url="https://www.consumerfinance.gov/data-research/hmda/historic-data/?geo=ny&records=all-records&field_descriptions=labels",
        )
        validate_temporal_dataset(metadata, external_metadata)
        external_probabilities = model.predict_proba(external_x)[:, 1]
        external_metrics = classification_metrics(external_y, external_probabilities, threshold)
        external_table, external_fairness = audit_groups(external_y, external_probabilities, external_groups, threshold)
        external_table.to_csv(output / "temporal_fairness_by_group.csv", index=False)
        save_json(output / "temporal_fairness_summary.json", external_fairness)
        known_lender = external_x["lender_key"].isin(set(x_train["lender_key"]))
        segments = {}
        for segment, mask in [("seen_lenders", known_lender), ("unseen_lenders", ~known_lender)]:
            segments[segment] = {"rows": int(mask.sum()), "metrics": classification_metrics(
                external_y.loc[mask], external_probabilities[mask], threshold,
            ) if mask.sum() and external_y.loc[mask].nunique() == 2 else None}
        result["temporal_evaluation"] = {
            "dataset": external_metadata, "metrics": external_metrics,
            "fairness_summary": external_fairness, "lender_segments": segments,
            "dummy_metrics": classification_metrics(external_y, trained["dummy"][0].predict_proba(external_x)[:, 1], 0.5),
            "selection_policy": "No 2016 labels used for feature/model/threshold selection; frozen before temporal evaluation",
        }
        result["auc_target_met"] = bool(external_metrics["roc_auc"] >= result["auc_target"])
        result["auc_target_evaluation"] = "Independent 2016 New York temporal evaluation"
        save_json(output / "temporal_metrics.json", result["temporal_evaluation"])
        make_figures(output / "temporal", comparison, external_y, external_probabilities, external_metrics,
                     external_table, importance, evaluation_label="Independent 2016 temporal evaluation")
        print(f"2016 temporal AUC={external_metrics['roc_auc']:.4f}; threshold unchanged at {threshold:.2f}", flush=True)
    result["elapsed_seconds"] = round(time.monotonic() - started, 2)
    save_json(output / "metrics.json", result)
    joblib.dump({"pipeline": model, "threshold": threshold, "metadata": result}, artifacts / "model.joblib")
    make_figures(output, comparison, target.iloc[test], probabilities, test_metrics, group_table, importance)
    write_report(output, result, comparison, importance, fairness)
    print(f"Finished. Test AUC={test_metrics['roc_auc']:.4f}; denial recall={test_metrics['denial_recall']:.4f}. "
          f"Report: {output / 'final_report.md'}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Local HMDA CSV; omitted: download/cache the public dataset")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--artifact-dir", default="artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tuning-rows", type=int, default=60000)
    parser.add_argument("--search-iterations", type=int, default=6)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--sample-rows", type=int, default=0, help="Optional stratified subset for a smoke run; 0 uses all rows")
    parser.add_argument("--temporal-data", help="Optional local 2016 New York CSV; otherwise download the official archive")
    parser.add_argument("--skip-temporal", action="store_true", help="Skip independent evaluation (e.g. smoke runs); does not establish the AUC target")
    args = parser.parse_args()
    if args.jobs < 1 or args.search_iterations < 1 or args.cv_folds < 2 or args.tuning_rows < 100:
        parser.error("jobs/search-iterations must be positive, cv-folds ≥2, and tuning-rows ≥100")
    if args.sample_rows and args.sample_rows < 200:
        parser.error("sample-rows must be 0 or at least 200")
    with threadpool_limits(limits=args.jobs), joblib.parallel_config(backend="loky", inner_max_num_threads=args.jobs):
        run(args)


if __name__ == "__main__":
    main()
