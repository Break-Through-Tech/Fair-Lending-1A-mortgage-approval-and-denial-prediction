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

from fair_lending.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, load_study, resolve_data_path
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


def make_figures(output, comparison, target, probabilities, metrics, group_table, importance):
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
    figure.suptitle("Held-out test performance against historical decisions")
    figure.tight_layout()
    figure.savefig(figures / "test_performance.png", bbox_inches="tight")
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(np.array(metrics["confusion_matrix"]), display_labels=["Denied", "Approved"]).plot(
        ax=axis, cmap="Blues", colorbar=False, values_format="d",
    )
    axis.set_title(f"Test predictions at threshold {metrics['threshold']:.2f}")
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
    figure.suptitle("Descriptive test group rates (known groups, n ≥ 100)")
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
    data, test = result["dataset"], result["test_metrics"]
    lines = [
        "# Mortgage Approval & Denial Prediction: Results and Bias Audit", "",
        "This study predicts **historical lending decisions**, not whether an applicant is creditworthy. "
        "It is a research analysis of New York's 2015 HMDA records, not a lending decision system.", "",
        "## Executive findings", "",
        f"- Selected model: **{result['selected_model']}**, chosen by validation ROC-AUC.",
        f"- Held-out test ROC-AUC: **{test['roc_auc']:.3f}**. The project's ≥0.80 target was **"
        + ("met" if test["roc_auc"] >= 0.80 else "not met") + "** after removing outcome leakage.",
        f"- Test accuracy: **{test['accuracy']:.1%}**; balanced accuracy: **{test['balanced_accuracy']:.1%}**; "
        f"macro F1: **{test['macro_f1']:.3f}**.",
        f"- Historical-denial recall: **{test['denial_recall']:.1%}**; historical-approval recall: **{test['approval_recall']:.1%}**.",
        f"- A single threshold of **{test['threshold']:.2f}** was chosen on validation balanced accuracy. "
        "It was not optimized on test results or individually by demographic group.",
        "- Excluding protected attributes does not establish fairness: geographic and income features can act as proxies.", "",
        "## Data and study population", "",
        f"Source: [Kaggle NY HMDA](https://www.kaggle.com/datasets/jboysen/ny-home-mortgage). "
        f"The source contains {data['raw_rows']:,} rows; {data['study_rows']:,} meet the target definition "
        f"({data['approved_rows']:,} approved, {data['denied_rows']:,} denied).",
        "", "Approved = action codes 1 (originated) or 2 (approved, not accepted); denied = code 3. "
        "Codes 4–8 are excluded, including preapproval-only decisions. "
        "Missing demographic codes remain explicit audit groups; sparse secondary race fields are not used. "
        "Race analysis uses only the primary reported race, which limits multiracial representation.", "",
        f"Rows used in this run: {result['used_rows']:,}. Splits: {result['splits']['train']:,} training, "
        f"{result['splits']['validation']:,} validation, {result['splits']['test']:,} test. Seed: {result['seed']}.", "",
        f"CSV SHA-256: `{data['csv_sha256']}`.", "",
        "## Methods and leakage prevention", "",
        "An explicit allowlist restricts inputs to applicant income, requested loan amount, loan/application "
        "characteristics, agency, county, and census context. Purchaser type, HOEPA status, rate spread, "
        "denial reasons, action labels, and edit-status fields are excluded. "
        "Applicant/co-applicant race, sex, and ethnicity are not predictive inputs. "
        "Loan-to-income is requested loan amount divided by annual income; it is **not** debt-to-income. "
        "Loan-to-area-income uses area median annual income with matching dollar units.", "",
        "All imputation, scaling, and categorical encoding are fitted inside each training fold. "
        "Nominal numeric codes are encoded as categories. Continuous predictors are median-imputed; "
        "one-hot pipelines additionally apply log1p and standardization. "
        "Histogram boosting uses ordinal codes marked as native categorical features; unknown levels become missing. "
        "No learned preprocessing sees validation or test rows.", "",
        f"Hyperparameters use {result['cv_folds']}-fold stratified CV on at most {result['tuning_rows']:,} training rows, "
        f"with up to {result['search_iterations']} candidate settings per model. "
        "Chosen settings are refitted on the full training split. Models are ranked on validation ROC-AUC. "
        "Validation is used for model and threshold selection, so its scores are selection estimates; "
        "the final model and a dummy baseline are evaluated on test only after selection. "
        "The saved model is the same model used for these test results; it is not subsequently refitted.", "",
        "## Model comparison", "",
        "| Model | CV AUC | Validation AUC | Validation balanced accuracy | Validation denial recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in comparison.to_dict("records"):
        lines.append(f"| {row['model']} | {format_value(row['cv_roc_auc'])} | {row['validation_roc_auc']:.3f} | "
                     f"{row['validation_balanced_accuracy']:.3f} | {row['validation_denial_recall']:.3f} |")
    lines.extend([
        "", "Each validation row uses its validation-selected threshold; AUC is threshold-independent. "
        "Dummy CV AUC is omitted because its prior-only score is 0.5 by construction.", "",
        "![Validation model comparison](figures/model_comparison.png)", "",
        "## Held-out test evaluation", "",
        "| Metric | Selected model | Dummy baseline |", "|---|---:|---:|",
    ])
    for key in ["roc_auc", "accuracy", "balanced_accuracy", "macro_f1", "denial_precision", "denial_recall", "approval_precision", "approval_recall"]:
        lines.append(f"| {key} | {test[key]:.3f} | {result['dummy_test_metrics'][key]:.3f} |")
    lines.extend([
        "", "![Test ROC and precision-recall](figures/test_performance.png)", "",
        "![Test confusion matrix](figures/confusion_matrix.png)", "",
        "## Bias audit", "",
        "Metrics below compare predictions with historical outcomes. They do not identify deserved approvals "
        "or establish why disparities exist. Positive label = approved.", "",
        "- **Demographic parity difference:** maximum minus minimum predicted approval rate across eligible groups.",
        "- **Demographic parity ratio:** minimum divided by maximum predicted approval rate.",
        "- **Equalized odds difference:** the larger of the approval true-positive-rate gap and false-positive-rate gap.",
        "- Smaller differences / ratios closer to 1 indicate closer rates, but no single metric proves fairness.", "",
        "| Attribute | Approval-rate gap | Approval-rate ratio | Equalized-odds gap | Eligible DP / EO groups |",
        "|---|---:|---:|---:|---:|",
    ])
    for attribute, metrics in fairness.items():
        lines.append(f"| {attribute} | {format_value(metrics['demographic_parity_difference'])} | "
                     f"{format_value(metrics['demographic_parity_ratio'])} | {format_value(metrics['equalized_odds_difference'])} | "
                     f"{metrics['eligible_dp_groups']} / {metrics['eligible_eo_groups']} |")
    lines.extend([
        "", "Parity summaries require known groups with at least 100 test rows. Equalized-odds summaries "
        "additionally require at least 20 approvals and 20 denials in each group. Unknown/not-applicable "
        "and small groups are retained in `fairness_by_group.csv` but excluded from the corresponding gap summary. "
        "Undefined rates remain missing. `fairness_summary.json` lists exclusions. "
        "Income groups use fixed annual-income boundaries of $50k, $100k, and $200k; missing income stays separate.", "",
        "![Group predictions and denial recall](figures/fairness_groups.png)", "",
        "**Implication:** audit differences can indicate that a model reproduces historical disparities. "
        "Inspect both erroneous denials and erroneous approvals by group before considering any operational use. "
        "Balanced class weights address outcome imbalance, not demographic fairness. "
        "These are descriptive estimates without confidence intervals; small-group differences need additional data.", "",
        "## Interpretation", "",
        "Permutation importance shuffles each original input in a validation-only sample and measures the loss "
        "in ROC-AUC. Error bars are standard deviations across three shuffles, not confidence intervals. "
        "Correlated inputs can share or mask importance; associations are not causal explanations.", "",
        "Top measured features: " + ", ".join(f"`{name}`" for name in importance.head(5)["feature"]) + ".", "",
        "![Feature importance](figures/feature_importance.png)", "",
        "## Limitations and recommendations", "",
        "1. The data covers one state and 2015. It lacks key underwriting variables such as credit score, "
        "verified debt-to-income, and loan-to-value. Collect appropriate additional predecision data before expanding scope.",
        "2. A stratified random split estimates same-population performance, not future-year, unseen-lender, "
        "or other-state generalization. Validate on later years and held-out lenders before any deployment.",
        "3. Outcomes encode historical institutional decisions and possible bias. They are not ground truth "
        "for repayment ability. Excluding protected inputs does not remove demographic proxies.",
        "4. Hyperparameter search is deliberately bounded. Expand training-only CV if warranted; "
        "use a fresh test set for later development after reviewing these test results.",
        "5. The model outputs scores, not guaranteed calibrated probabilities. Evaluate calibration and "
        "choose costs/thresholds with domain stakeholders before using scores to make decisions.",
        "6. This repository delivers a reproducible research pipeline and report. It does not implement "
        "an automatic approval service, adverse-action explanations, or production monitoring.", "",
        "## Reproduce and inspect", "",
        "See the repository README for installation and commands. Machine-readable metrics, CV tables, "
        "group counts, feature importance, and a model card accompany this report. The model and preprocessor "
        "are saved together under `artifacts/model.joblib`; generated model/data files are not committed.", "",
        "## References", "",
        "- [HMDA record codes](https://files.consumerfinance.gov/hmda-historic-data-dictionaries/lar_record_codes.pdf)",
        "- [scikit-learn: common pitfalls and leakage](https://scikit-learn.org/stable/common_pitfalls.html)",
        "- [Fairlearn: assessment metrics](https://fairlearn.org/main/user_guide/assessment/common_fairness_metrics.html)", "",
    ])
    (output / "final_report.md").write_text("\n".join(lines), encoding="utf-8")
    card = [
        "# Model Card", "", f"Model: **{result['selected_model']}**. Positive label: historical approval.", "",
        "**Intended use:** research, education, and descriptive auditing of New York 2015 HMDA decisions.", "",
        "**Out of scope:** creditworthiness assessment, automated lending, individual eligibility recommendations, "
        "or claims about present-day lending outcomes.", "",
        f"**Test evaluation:** AUC {test['roc_auc']:.3f}; denial recall {test['denial_recall']:.3f}; "
        f"approval recall {test['approval_recall']:.3f}; threshold {test['threshold']:.2f}.", "",
        "**Sensitive attributes:** primary applicant race, sex, ethnicity, and income bands are audited. "
        "Race, sex, and ethnicity are not input features. Location and census inputs can still act as proxies.", "",
        "**Limitations:** old single-state data, historical labels, missing underwriting factors, random rather "
        "than temporal/lender holdouts, and no causal or calibration guarantees. "
        "Read [the full audit](final_report.md) and `fairness_by_group.csv` before interpreting scores.", "",
    ]
    (output / "model_card.md").write_text("\n".join(card), encoding="utf-8")
    presentation = [
        "# Mortgage Approval & Denial Prediction", "",
        "Break Through Tech AI Studio — Fall 2026", "",
        "Prisha Babel · Emily Thach · Karandeep Singh", "", "---", "",
        "## 1. Problem and scope", "",
        "Predict historical mortgage application decisions and make model behavior and demographic disparities visible. "
        "This is research on New York's 2015 HMDA records, not an automated lending service.", "", "---", "",
        "## 2. Data and target", "",
        f"- {data['raw_rows']:,} source rows; {data['study_rows']:,} standard application decisions.",
        "- Approved: originated or approved but not accepted. Denied: standard application denial.",
        "- Withdrawals, incomplete files, purchased loans, and preapproval-only decisions excluded.",
        "- Protected demographics retained separately for auditing.", "", "---", "",
        "## 3. Reliable evaluation", "",
        "- Removed outcome leakage: purchaser type, denial reasons, HOEPA status, and other postdecision fields.",
        "- Training-only preprocessing and CV; 60/20/20 train/validation/test split.",
        "- Compared dummy, logistic regression, decision tree, random forest, and gradient boosting.",
        "- Selected by validation AUC, then chose one global threshold by validation balanced accuracy.", "", "---", "",
        "## 4. Results", "",
        f"- Selected: **{result['selected_model']}**.",
        f"- Test AUC: **{test['roc_auc']:.3f}**; balanced accuracy: **{test['balanced_accuracy']:.1%}**.",
        f"- Denial recall: **{test['denial_recall']:.1%}**; approval recall: **{test['approval_recall']:.1%}**.",
        "- AUC target ≥0.80: **" + ("met" if test["roc_auc"] >= .8 else "not met") + "**.",
        "- Accuracy alone obscures the cost of missing denied applications.", "",
        "![Model comparison](figures/model_comparison.png)", "", "---", "",
        "## 5. Bias audit", "",
        "- Assessed primary race, sex, ethnicity, and income bands.",
        "- Reported approval-rate differences/ratios, equalized-odds differences, and group error rates.",
        "- Unknown and small groups remain in detail tables with explicit summary exclusions.",
        "- Historical labels can encode bias; removing protected inputs does not eliminate proxies.", "",
    ]
    for attribute, metrics in fairness.items():
        presentation.append(f"- {attribute}: predicted-approval gap {format_value(metrics['demographic_parity_difference'])}; "
                            f"equalized-odds gap {format_value(metrics['equalized_odds_difference'])}.")
    presentation.extend([
        "", "---", "", "## 6. Interpretation and limitations", "",
        "- Validation permutation importance identifies associations, not causal drivers.",
        "- Missing credit score, verified debt-to-income, and loan-to-value constrain conclusions.",
        "- Old single-state data and random splits do not establish future-year or unseen-lender performance.",
        "- Group rates are descriptive estimates without uncertainty intervals.", "", "---", "",
        "## 7. Recommendations and handoff", "",
        "- Obtain richer predecision data and independent temporal/lender evaluation sets.",
        "- Review group errors and calibration with domain stakeholders before operational consideration.",
        "- Reproduce with `python -m fair_lending.train`; inspect `final_report.md` and `model_card.md`.",
        "- Package includes inference CLI, pinned dependencies, tests, and GitHub Actions.", "",
    ])
    (output / "presentation.md").write_text("\n".join(presentation), encoding="utf-8")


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
    print(f"Evaluating selected model {selected_name} on untouched test rows...", flush=True)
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
        "selection_metric": "validation ROC-AUC", "threshold_metric": "validation balanced accuracy",
        "test_metrics": test_metrics, "dummy_test_metrics": dummy_metrics,
        "auc_target": 0.80, "auc_target_met": bool(test_metrics["roc_auc"] >= 0.80),
        "versions": {name: version(name) for name in ["numpy", "pandas", "scikit-learn", "scipy", "joblib", "matplotlib"]},
        "python_version": platform.python_version(), "elapsed_seconds": round(time.monotonic() - started, 2),
    }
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
    parser.add_argument("--tuning-rows", type=int, default=30000)
    parser.add_argument("--search-iterations", type=int, default=3)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--sample-rows", type=int, default=0, help="Optional stratified subset for a smoke run; 0 uses all rows")
    args = parser.parse_args()
    if args.jobs < 1 or args.search_iterations < 1 or args.cv_folds < 2 or args.tuning_rows < 100:
        parser.error("jobs/search-iterations must be positive, cv-folds ≥2, and tuning-rows ≥100")
    if args.sample_rows and args.sample_rows < 200:
        parser.error("sample-rows must be 0 or at least 200")
    with threadpool_limits(limits=args.jobs), joblib.parallel_config(backend="loky", inner_max_num_threads=args.jobs):
        run(args)


if __name__ == "__main__":
    main()
