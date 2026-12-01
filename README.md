# Mortgage Approval & Denial Prediction

A Break Through Tech AI Studio / AI4All research project predicting historical mortgage decisions and examining demographic disparities in New York HMDA records.

**Team:** Prisha Babel, Emily Thach, Karandeep Singh

**Challenge advisor:** David Taiwo Balogun

**Program:** Break Through Tech AI Studio, Fall 2026

## Results and project status

The frozen model achieved **0.814 ROC-AUC on independent 2016 New York data**, meeting the **0.80 target**. It uses a model and threshold selected exclusively from 2015 training/validation data. The 2016 labels are loaded only after selection. Historical approval is an institutional decision, not a creditworthiness or repayment label.

| Requirement | Current status |
|---|---|
| EDA, target definition, preprocessing, model comparison and tuning | Implemented |
| Independent separate-year AUC ≥0.80 | **Met: 0.814 on 2016 data** |
| F1, precision/recall, feature interpretation and demographic audit | Reported with limitations |
| Reproducible notebook, CLI, environment and CI | Implemented |
| Final presentation | Editable deck, PDF and speaker notes prepared |
| Live presentation delivery | **Team action remains** |
| Demonstrated demographic fairness or operational lending readiness | **Not established** |

Read the [final report](reports/final_report.md), [model card](reports/model_card.md), and [temporal evaluation metadata](reports/temporal_metrics.json). The project tracks historical decisions and their disparities. It does not provide eligibility recommendations or automated lending.

## Data, target and exploration

| Dataset | Source rows | Standard decisions | Approved | Denied |
|---|---:|---:|---:|---:|
| 2015 development, Kaggle NY HMDA | 439,654 | 321,931 | 242,234 | 79,697 |
| 2016 independent evaluation, CFPB NY | 477,313 | 346,033 | 260,745 | 85,288 |

Approved = `action_taken` 1 (originated) or 2 (approved, not accepted); denied = 3. Withdrawals, incomplete files, purchases and preapproval-only decisions are excluded. The 2015 source has 78 columns. Four preapproval denials included in the earliest baseline are outside this standard-application study.

The EDA identifies class imbalance, skewed income and loan amounts, conditional missingness in denial/secondary-race fields, and missing demographic reporting. In the 2015 source, median income is $90,000 versus mean income about $140,146; median loan amount is $208,000 versus mean about $333,324. Study income is missing in 24,518 2015 rows. The pipeline learns numeric imputation from training data and preserves unknown demographic groups for the audit.

Sources: [Kaggle NY HMDA 2015](https://www.kaggle.com/datasets/jboysen/ny-home-mortgage), [official CFPB historical archive](https://www.consumerfinance.gov/data-research/hmda/historic-data/?geo=ny&records=all-records&field_descriptions=labels), and [HMDA record codes](https://files.consumerfinance.gov/hmda-historic-data-dictionaries/lar_record_codes.pdf). `reports/metrics.json` records dataset SHA-256 fingerprints and source years/states.

## Corrections and model improvement

| Original issue or limitation | Current implementation |
|---|---|
| Purchaser information revealed postdecision outcomes | Explicit feature allowlist excludes purchaser type, HOEPA status, rate spread, denial reasons, edit status and action labels |
| Imputation happened before splitting | Fit preprocessing inside each training/CV fold |
| Nominal numeric codes were scaled as measurements | Treat nominal loan/application fields as categories |
| A model labeled balanced omitted class weights | Search actual class-weight settings and record the selected configuration |
| Only logistic regression was implemented | Compare dummy, logistic regression, decision tree, random forest and histogram boosting |
| No fairness metrics or complete handoff | Add group audits, interpretation, reports, inference, tests, CI and final presentation |
| The v1 clean model achieved AUC 0.773 | Add legitimate known-at-application lender identity, encoded with training-only cross-fitting; verify the frozen improvement on separate 2016 data |

Lender keys combine `agency_abbr` with `respondent_id` while preserving leading zeros. `TargetEncoder.fit_transform` cross-fits training rows in five folds. Each row's encoding comes from other folds. Validation/test/inference transformations use only fitted training information; unseen lenders receive the training outcome prior. This encoder is inside every outer CV pipeline. It improves prediction of historical institution behavior and can also reproduce institutional bias.

The legacy **84.18% accuracy** used outcome-related features and is not a clean benchmark. The **v1 AUC 0.773** used clean features without lender identity. The original 2015 holdout has already been reviewed, so v2 reports it for comparison and uses **2016 as the independent evaluation**. V1 metadata is preserved under [reports/history/v1](reports/history/v1).

## Evaluation design and model comparison

| Stage | Rows | Use |
|---|---:|---|
| 2015 training | 193,158 | Fit preprocessing and models, training-only hyperparameter CV |
| 2015 validation | 64,386 | Rank models by ROC-AUC and select one global threshold |
| 2015 historical holdout | 64,387 | Previously reviewed comparison, not a new independent test |
| 2016 temporal holdout | 346,033 | Independent evaluation after freezing model and threshold |

The 2015 split is stratified 60/20/20 with seed 42. Tuning uses 60,000 training rows, 3 outer folds and up to 6 sampled configurations per non-dummy model. Each selected configuration is refitted on all training rows. No 2016 label participates in feature choice, hyperparameter search, model ranking or threshold selection. Future development after this evaluation requires new independent evaluation data.

| Model | 2015 validation AUC | Validation balanced accuracy | Threshold |
|---|---:|---:|---:|
| hist_gradient_boosting | 0.819 | 74.00% | 0.77 |
| random_forest | 0.818 | 74.10% | 0.74 |
| decision_tree | 0.792 | 72.10% | 0.76 |
| logistic_regression | 0.791 | 72.40% | 0.50 |
| dummy | 0.500 | 50.00% | 0.50 |

The selected model is **hist_gradient_boosting**. The validation-selected global threshold is **0.77** and remains unchanged for 2016. Validation scores reflect selection and are not independent performance estimates. ROC-AUC is threshold-independent. See [model_comparison.csv](reports/model_comparison.csv) and `reports/cv_*.csv` for the search evidence and actual parameters.

![Validation model comparison](reports/figures/model_comparison.png)

## Independent 2016 results

| Metric | Frozen selected model | Dummy baseline |
|---|---:|---:|
| roc_auc | 0.8135 | 0.5000 |
| accuracy | 0.7187 | 0.7535 |
| balanced_accuracy | 0.7320 | 0.5000 |
| macro_f1 | 0.6807 | 0.4297 |
| approval_precision | 0.8992 | 0.7535 |
| approval_recall | 0.7057 | 1.0000 |
| denial_precision | 0.4574 | 0.0000 |
| denial_recall | 0.7582 | 0.0000 |

All metric values above are fractions except ROC-AUC and F1, which also use the 0–1 scale. The selected model has **73.2% balanced accuracy** and **75.8% historical-denial recall**. The majority-approval dummy has higher raw accuracy but detects no denials. The threshold trades disagreements across historical classes and does not establish justified lending decisions.

| Historical outcome | Predicted denied | Predicted approved |
|---|---:|---:|
| Denied | 64,668 | 20,620 |
| Approved | 76,729 | 184,016 |

![Independent temporal ROC and precision-recall](reports/temporal/figures/test_performance.png)

### Important limitation: unseen lenders

| 2016 lender segment | Rows | ROC-AUC |
|---|---:|---:|
| seen_lenders | 333,581 | 0.818 |
| unseen_lenders | 12,452 | 0.645 |

Unseen-lender performance is substantially weaker. Meeting the aggregate AUC target does not establish reliable performance for new institutions. The fallback uses the frozen training prior; it was not repaired or retuned using 2016 outcomes.

## Fairness findings on independent 2016 data

Positive label = historical approval. Demographic parity difference measures the maximum-minus-minimum predicted approval rate; its ratio is minimum divided by maximum. Equalized-odds difference is the larger approval TPR or FPR gap. Zero differences and ratios of one indicate equal measured rates, not proof of fairness.

| Attribute | Approval-rate gap (percentage points) | Approval-rate ratio | Equalized-odds gap (percentage points) | Eligible DP / EO groups |
|---|---:|---:|---:|---:|
| race | 31.71 | 0.498 | 21.11 | 5 / 5 |
| sex | 3.88 | 0.937 | 2.79 | 2 / 2 |
| ethnicity | 12.77 | 0.792 | 9.64 | 2 / 2 |
| income_band | 31.45 | 0.564 | 23.04 | 4 / 4 |

Known groups need at least 100 records for parity summaries. Equalized-odds summaries additionally require at least 20 approvals and 20 denials. Unknown/not-applicable and small groups remain visible in [the detailed table](reports/temporal_fairness_by_group.csv) but are excluded from corresponding summaries. [The summary](reports/temporal_fairness_summary.json) records exclusions. Income uses fixed $50k/$100k/$200k boundaries; missing income stays separate. Undefined rates stay missing.

Race uses only the primary reported race, limiting multiracial representation. These are aggregate descriptive comparisons without confidence intervals or causal identification. Class balancing addresses outcome imbalance, not demographic fairness. Geography, income, census minority-population context and lender identity can act as demographic proxies. Historical labels can encode bias.

![Independent temporal group rates](reports/temporal/figures/fairness_groups.png)

## Feature interpretation

Validation permutation importance uses up to 2,000 rows and three shuffles. The table reports the mean decrease in validation ROC-AUC after shuffling an original input.

| Feature | Mean AUC decrease |
|---|---:|
| `lender_key` | 0.1658 |
| `loan_to_income` | 0.0402 |
| `loan_purpose` | 0.0325 |
| `applicant_income_000s` | 0.0170 |
| `agency_abbr` | 0.0130 |
| `county_name` | 0.0116 |

Associations do not establish causation. Correlated features can share or mask importance. Shuffle standard deviations in [feature_importance.csv](reports/feature_importance.csv) are not confidence intervals. Loan-to-income here is requested loan divided by annual income, not verified debt-to-income.

## Setup and reproduction

Use **Python 3.12**, CPU execution, and the pinned dependencies:

```bash
git clone --branch regression-model https://github.com/Break-Through-Tech/Fair-Lending-1A-mortgage-approval-and-denial-prediction.git
cd Fair-Lending-1A-mortgage-approval-and-denial-prediction
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m fair_lending.train
```

On Windows use `.venv\Scripts\activate`. The final handoff PR must be merged into `regression-model` before that branch contains this version. Training downloads/caches Kaggle 2015 training data and official CFPB 2016 New York evaluation data. For local files:

```bash
python -m fair_lending.train --data /path/to/ny_hmda_2015.csv --temporal-data /path/to/ny_hmda_2016.csv
```

The temporal guard verifies different dataset fingerprints, source year 2015/2016, and New York state codes. Downloaded data and generated model files are ignored by Git. Compare source fingerprints and software versions in [metrics.json](reports/metrics.json) for reproduction. Training defaults match the committed run: seed 42, 60,000 tuning rows, 3 folds, 6 sampled settings, and two workers.

A smaller functional run:

```bash
python -m fair_lending.train --sample-rows 3000 --tuning-rows 1500 --search-iterations 1 --cv-folds 2 --skip-temporal --output-dir reports_smoke --artifact-dir artifacts/smoke
```

`--skip-temporal` does not establish the AUC target. Later model changes require new independent evaluation rather than repeated optimization against the reported 2016 score.

## Notebook and inference

[FairLending1A.ipynb](FairLending1A.ipynb) preserves the EDA and documents the full pipeline. Install Jupyter optionally with `python -m pip install jupyterlab`, then run `jupyter lab` from the cloned repository. A clean checkout trains and evaluates. Existing matching artifacts can be reused with `RETRAIN_MODELS = False`; the notebook verifies the dataset and model/report metadata. Colab also requires cloning the repository, installing requirements, and setting the working directory to the clone.

After training:

```bash
python -m fair_lending.predict --input /path/to/applications.csv --output artifacts/predictions.csv
```

The input requires **17 raw fields**: `applicant_income_000s`, `loan_amount_000s`, `hud_median_family_income`, `minority_population`, `population`, `tract_to_msamd_income`, `number_of_1_to_4_family_units`, `number_of_owner_occupied_units`, `agency_abbr`, `county_name`, `loan_type`, `loan_purpose`, `property_type`, `owner_occupancy`, `lien_status`, `preapproval`, and **`respondent_id`**. Read respondent IDs as strings to preserve leading zeros. Outcome labels and protected attributes are unnecessary. Unknown categories and lenders are supported; missing required columns raise a clear error. Outputs are zero-based row number, historical-approval score, predicted historical class, and threshold. Scores are not guaranteed calibrated probabilities.

## Presentation and project handoff

- [Final editable PowerPoint](reports/presentation/Fair_Lending_Final_Presentation.pptx)
- [PDF for review](reports/presentation/Fair_Lending_Final_Presentation.pdf)
- [Speaker notes and source citations](reports/presentation/speaker_notes.md)
- [Delivery checklist](docs/delivery_checklist.md)
- Board tasks are prepared in [project_board.json](docs/project_board.json); publishing requires GitHub Projects access.

The team still needs to review/merge the final PR, assign speakers, rehearse, and deliver the presentation. The board must not mark live delivery complete until it actually happens.

## Outputs and checks

| Output | Contents |
|---|---|
| `reports/final_report.md`, `reports/model_card.md` | Methods, evaluation, bias findings, limitations and intended use |
| `reports/metrics.json`, `reports/model_comparison.csv`, `reports/cv_*.csv` | Training provenance, search evidence and historical comparison |
| `reports/temporal_metrics.json` | Independent 2016 results, fingerprints and lender segments |
| `reports/temporal_fairness_*.csv/json` | Independent-year group audit and eligibility rules |
| `reports/feature_importance.csv`, `reports/figures/`, `reports/temporal/figures/` | Interpretation and evaluation charts |
| `reports/history/v1/` | Earlier clean-model evidence without lender identity |
| `artifacts/model.joblib` | Locally generated pipeline, threshold and metadata |

```bash
python -m unittest discover -s tests -v
python -m compileall -q fair_lending
python scripts/update_readme.py
```

Regression tests cover label filtering, leakage controls, split separation, nominal categories, cross-fitted lender encoding, unknown lenders, temporal provenance, fairness calculations, and saved-model inference. They use synthetic data and need no downloads. GitHub Actions runs tests and compilation.

## Limitations and next steps

Both years are old and cover New York. The data omits credit scores, verified debt-to-income, loan-to-value and other important underwriting factors. The independent 2016 result provides separate-year evidence but does not establish present-day or nationwide performance. Unseen-lender performance remains weak. Additional independent data, calibration checks, intersectional audits, uncertainty estimates and stakeholder-defined error costs are needed before broader consideration.

No project license has been selected. The team and advisor should agree on license terms; the original dataset sources govern data use. Thanks to Break Through Tech AI Studio, AI4All and the project advisors.
