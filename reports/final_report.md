# Mortgage Approval & Denial Prediction: Results and Bias Audit

This study predicts **historical lending decisions**, not whether an applicant is creditworthy. It is a research analysis of New York's 2015 HMDA records, not a lending decision system.

## Executive findings

- Selected model: **hist_gradient_boosting**, chosen by validation ROC-AUC.
- Held-out test ROC-AUC: **0.773**. The project's ≥0.80 target was **not met** after removing outcome leakage.
- Test accuracy: **70.2%**; balanced accuracy: **70.4%**; macro F1: **0.660**.
- Historical-denial recall: **70.8%**; historical-approval recall: **70.0%**.
- A single threshold of **0.51** was chosen on validation balanced accuracy. It was not optimized on test results or individually by demographic group.
- Excluding protected attributes does not establish fairness: geographic and income features can act as proxies.

## Data and study population

Source: [Kaggle NY HMDA](https://www.kaggle.com/datasets/jboysen/ny-home-mortgage). The source contains 439,654 rows; 321,931 meet the target definition (242,234 approved, 79,697 denied).

Approved = action codes 1 (originated) or 2 (approved, not accepted); denied = code 3. Codes 4–8 are excluded, including preapproval-only decisions. Missing demographic codes remain explicit audit groups; sparse secondary race fields are not used. Race analysis uses only the primary reported race, which limits multiracial representation.

Rows used in this run: 321,931. Splits: 193,158 training, 64,386 validation, 64,387 test. Seed: 42.

CSV SHA-256: `1320022532c5985707464080d18d1341914fb9f2a6373db5bab4ea6c82d3d7c0`.

## Methods and leakage prevention

An explicit allowlist restricts inputs to applicant income, requested loan amount, loan/application characteristics, agency, county, and census context. Purchaser type, HOEPA status, rate spread, denial reasons, action labels, and edit-status fields are excluded. Applicant/co-applicant race, sex, and ethnicity are not predictive inputs. Loan-to-income is requested loan amount divided by annual income; it is **not** debt-to-income. Loan-to-area-income uses area median annual income with matching dollar units.

All imputation, scaling, and categorical encoding are fitted inside each training fold. Nominal numeric codes are encoded as categories. Continuous predictors are median-imputed; one-hot pipelines additionally apply log1p and standardization. Histogram boosting uses ordinal codes marked as native categorical features; unknown levels become missing. No learned preprocessing sees validation or test rows.

Hyperparameters use 3-fold stratified CV on at most 30,000 training rows, with up to 3 candidate settings per model. Chosen settings are refitted on the full training split. Models are ranked on validation ROC-AUC. Validation is used for model and threshold selection, so its scores are selection estimates; the final model and a dummy baseline are evaluated on test only after selection. The saved model is the same model used for these test results; it is not subsequently refitted.

## Model comparison

| Model | CV AUC | Validation AUC | Validation balanced accuracy | Validation denial recall |
|---|---:|---:|---:|---:|
| hist_gradient_boosting | 0.750 | 0.774 | 0.705 | 0.713 |
| random_forest | 0.751 | 0.763 | 0.697 | 0.674 |
| decision_tree | 0.720 | 0.754 | 0.690 | 0.681 |
| logistic_regression | 0.730 | 0.737 | 0.678 | 0.689 |
| dummy | Not estimable | 0.500 | 0.500 | 0.000 |

Each validation row uses its validation-selected threshold; AUC is threshold-independent. Dummy CV AUC is omitted because its prior-only score is 0.5 by construction.

![Validation model comparison](figures/model_comparison.png)

## Held-out test evaluation

| Metric | Selected model | Dummy baseline |
|---|---:|---:|
| roc_auc | 0.773 | 0.500 |
| accuracy | 0.702 | 0.752 |
| balanced_accuracy | 0.704 | 0.500 |
| macro_f1 | 0.660 | 0.429 |
| denial_precision | 0.437 | 0.000 |
| denial_recall | 0.708 | 0.000 |
| approval_precision | 0.879 | 0.752 |
| approval_recall | 0.700 | 1.000 |

![Test ROC and precision-recall](figures/test_performance.png)

![Test confusion matrix](figures/confusion_matrix.png)

## Bias audit

Metrics below compare predictions with historical outcomes. They do not identify deserved approvals or establish why disparities exist. Positive label = approved.

- **Demographic parity difference:** maximum minus minimum predicted approval rate across eligible groups.
- **Demographic parity ratio:** minimum divided by maximum predicted approval rate.
- **Equalized odds difference:** the larger of the approval true-positive-rate gap and false-positive-rate gap.
- Smaller differences / ratios closer to 1 indicate closer rates, but no single metric proves fairness.

| Attribute | Approval-rate gap | Approval-rate ratio | Equalized-odds gap | Eligible DP / EO groups |
|---|---:|---:|---:|---:|
| race | 0.351 | 0.473 | 0.259 | 5 / 5 |
| sex | 0.039 | 0.937 | 0.035 | 2 / 2 |
| ethnicity | 0.114 | 0.815 | 0.090 | 2 / 2 |
| income_band | 0.349 | 0.538 | 0.341 | 4 / 4 |

Parity summaries require known groups with at least 100 test rows. Equalized-odds summaries additionally require at least 20 approvals and 20 denials in each group. Unknown/not-applicable and small groups are retained in `fairness_by_group.csv` but excluded from the corresponding gap summary. Undefined rates remain missing. `fairness_summary.json` lists exclusions. Income groups use fixed annual-income boundaries of $50k, $100k, and $200k; missing income stays separate.

![Group predictions and denial recall](figures/fairness_groups.png)

**Implication:** audit differences can indicate that a model reproduces historical disparities. Inspect both erroneous denials and erroneous approvals by group before considering any operational use. Balanced class weights address outcome imbalance, not demographic fairness. These are descriptive estimates without confidence intervals; small-group differences need additional data.

## Interpretation

Permutation importance shuffles each original input in a validation-only sample and measures the loss in ROC-AUC. Error bars are standard deviations across three shuffles, not confidence intervals. Correlated inputs can share or mask importance; associations are not causal explanations.

Top measured features: `loan_purpose`, `agency_abbr`, `loan_to_income`, `applicant_income_000s`, `county_name`.

![Feature importance](figures/feature_importance.png)

## Limitations and recommendations

1. The data covers one state and 2015. It lacks key underwriting variables such as credit score, verified debt-to-income, and loan-to-value. Collect appropriate additional predecision data before expanding scope.
2. A stratified random split estimates same-population performance, not future-year, unseen-lender, or other-state generalization. Validate on later years and held-out lenders before any deployment.
3. Outcomes encode historical institutional decisions and possible bias. They are not ground truth for repayment ability. Excluding protected inputs does not remove demographic proxies.
4. Hyperparameter search is deliberately bounded. Expand training-only CV if warranted; use a fresh test set for later development after reviewing these test results.
5. The model outputs scores, not guaranteed calibrated probabilities. Evaluate calibration and choose costs/thresholds with domain stakeholders before using scores to make decisions.
6. This repository delivers a reproducible research pipeline and report. It does not implement an automatic approval service, adverse-action explanations, or production monitoring.

## Reproduce and inspect

See the repository README for installation and commands. Machine-readable metrics, CV tables, group counts, feature importance, and a model card accompany this report. The model and preprocessor are saved together under `artifacts/model.joblib`; generated model/data files are not committed.

## References

- [HMDA record codes](https://files.consumerfinance.gov/hmda-historic-data-dictionaries/lar_record_codes.pdf)
- [scikit-learn: common pitfalls and leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [Fairlearn: assessment metrics](https://fairlearn.org/main/user_guide/assessment/common_fairness_metrics.html)
