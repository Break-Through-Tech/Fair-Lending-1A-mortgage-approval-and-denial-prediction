# Mortgage Approval & Denial Prediction

A reproducible Break Through Tech AI Studio / AI4All research project using New York's 2015 HMDA records to model historical mortgage approvals and denials and examine group disparities.

**Team:** Prisha Babel, Emily Thach, Karandeep Singh

**Challenge advisor:** David Taiwo Balogun

**Program:** Break Through Tech AI Studio, Fall 2026

## Project goal and current status

The project predicts **historical approval/denial decisions** and examines whether prediction patterns and errors differ across demographic groups. The labels describe institutional decisions; they do not establish an applicant's creditworthiness or deserved outcome.

| Deliverable or goal | Status |
|---|---|
| EDA, explicit target definition, and reproducible preprocessing | Implemented |
| Baseline, model comparison, and training-only hyperparameter search | Implemented |
| Held-out evaluation, interpretation, and demographic bias audit | Implemented |
| Notebook, inference CLI, report, model card, presentation outline, and CI | Implemented |
| Test ROC-AUC ≥0.80 | **Not met: 0.773** |
| Demonstrated demographic fairness or readiness for lending decisions | **Not established** |

Read the [final results and bias audit](reports/final_report.md), [model card](reports/model_card.md), and [presentation outline](reports/presentation.md). All numbers below come from the committed [run metadata](reports/metrics.json), [model comparison](reports/model_comparison.csv), [group audit](reports/fairness_by_group.csv), and [feature importance](reports/feature_importance.csv).

## Dataset and exploration findings

The [NY HMDA dataset](https://www.kaggle.com/datasets/jboysen/ny-home-mortgage) contains **439,654 records and 78 columns** covering New York in 2015. The study retains **321,931 standard application decisions**:

| Population | Records | Share of study |
|---|---:|---:|
| Approved: action code 1 (originated) or 2 (approved, not accepted) | 242,234 | 75.24% |
| Denied: action code 3 | 79,697 | 24.76% |
| Total modeled population | 321,931 | 100% |

The other **117,723 records** are excluded: withdrawals, incomplete files, purchased loans, and preapproval-only decisions. Purchased loans are not new approval decisions. Four code-7 preapproval denials included in the earlier baseline are excluded here to keep a consistent standard-application population.

Key EDA findings:

- **Class imbalance:** about three quarters of study records are approvals, so high accuracy can coexist with poor denial detection.
- **Skewed financial variables:** across the source dataset, median applicant income is $90,000 versus a mean of about $140,146; median loan amount is $208,000 versus a mean of about $333,324. One-hot pipelines use log transforms to reduce skew before scaling.
- **Missing income:** income is absent in 61,003 source records (13.88%) and 24,518 study records (7.62%). Training-fitted median imputation handles numeric missingness.
- **Conditional missingness:** secondary race fields and denial reasons are sparse partly because they apply only to particular records. Missingness is interpreted in context; denial reasons are excluded from predictors because they reveal the decision.
- **Demographic reporting gaps:** unknown/not-applicable demographic codes remain visible in the audit rather than being assigned to known groups.

## What the code review found and corrected

| Finding in the earlier baseline | Change in the completed pipeline |
|---|---|
| `purchaser_type` exposed loan origination/sale information recorded after the modeled decision | Use an explicit feature allowlist; exclude purchaser type, HOEPA status, denial reasons, rate spread, edit status, and action labels |
| Numerical medians were computed before the train/test split | Fit imputation inside each training fold and retain it in the saved pipeline |
| Numeric category codes were scaled as continuous measurements | Explicitly encode nominal loan/application categories |
| The final model was labeled “balanced” but omitted `class_weight='balanced'` | Include actual class-weight choices in hyperparameter search; the selected boosting model uses balanced weights |
| The notebook reported accuracy and a classification report without the required ROC-AUC or a demographic audit | Add ROC-AUC, both classes' precision/recall, balanced accuracy, macro F1, confusion matrix, and group metrics |
| Only logistic regression was implemented; improvement strategies were prose | Implement and compare logistic regression, decision tree, random forest, histogram gradient boosting, and a dummy baseline |
| README and dependencies were template/empty files | Document execution and interpretation, pin dependencies, add regression tests and CI |

The earlier **84.18% accuracy is not a comparable clean benchmark** because outcome-related features were included. The current study population and decision threshold also differ. The lower reported accuracy should not be interpreted as the isolated effect of any one correction.

## Evaluation design

| Stage | Records | Purpose |
|---|---:|---|
| Training | 193,158 | Fit preprocessing and models; tune settings using training-only CV |
| Validation | 64,386 | Rank models by ROC-AUC and select one global threshold by balanced accuracy |
| Test | 64,387 | Evaluate the selected model after model and threshold choices are final |

The split is stratified **60/20/20**, with seed **42**. Hyperparameter search uses **30,000 training rows**, **three stratified folds**, and **three sampled configurations per non-dummy model**. Each selected configuration is then fitted on the complete training split. Validation estimates reflect model/threshold selection; they are not independent final performance estimates.

### Model comparison

| Model | Validation ROC-AUC | Validation balanced accuracy | Validation-selected threshold |
|---|---:|---:|---:|
| **Histogram gradient boosting — selected** | **0.774** | **70.50%** | **0.51** |
| Random forest | 0.763 | 69.68% | 0.72 |
| Decision tree | 0.754 | 69.03% | 0.49 |
| Logistic regression | 0.737 | 67.75% | 0.50 |
| Dummy prior/majority-approval baseline | 0.500 | 50.00% | 0.50 |

Each row's balanced accuracy uses its validation-selected threshold; ROC-AUC does not depend on that threshold. The dummy uses 0.50. Cross-validation details and selected parameters are in [model_comparison.csv](reports/model_comparison.csv) and the `reports/cv_*.csv` files. The four predictive models are compared on validation; only the selected model and dummy receive final test evaluation.

![Validation model comparison](reports/figures/model_comparison.png)

### Held-out test results

| Metric | Selected boosting model | Dummy baseline |
|---|---:|---:|
| ROC-AUC | **0.773** | 0.500 |
| Accuracy | 70.18% | 75.24% |
| Balanced accuracy | **70.38%** | 50.00% |
| Macro F1 | **0.660** | 0.429 |
| Historical-approval precision | 87.92% | 75.24% |
| Historical-approval recall | 69.99% | 100.00% |
| Historical-denial precision | 43.69% | 0.00% |
| Historical-denial recall | **70.77%** | 0.00% |

The selected model uses a **0.51 threshold**, chosen on validation balanced accuracy. Its selected settings are balanced class weights, learning rate 0.05, 31 maximum leaf nodes, 100 minimum samples per leaf, and L2 regularization 0.0. [The modeling code](fair_lending/modeling.py) records the remaining estimator defaults, including 200 maximum boosting iterations with early stopping.

| Historical outcome | Predicted denied | Predicted approved |
|---|---:|---:|
| Denied | 11,281 | 4,659 |
| Approved | 14,540 | 33,907 |

The dummy obtains higher accuracy by predicting every application as approved, detecting no historical denials. The selected model detects more denials at the cost of misclassifying some historical approvals. **The challenge's 0.80 ROC-AUC target remains unmet.** Threshold adjustments cannot change ROC-AUC, and these results do not establish that predicted denials are justified lending decisions.

![Held-out test ROC and precision-recall curves](reports/figures/test_performance.png)

## Fairness findings

The audit uses primary applicant **race, sex, ethnicity, and fixed income bands**, with historical approval as the positive class. Race, sex, and ethnicity are held outside the predictor set. County, income, and census minority-population features can still act as demographic proxies.

- **Demographic parity gap:** maximum minus minimum predicted approval rate across eligible groups.
- **Demographic parity ratio:** minimum divided by maximum predicted approval rate.
- **Equalized-odds gap:** the larger of the approval true-positive-rate gap and false-positive-rate gap.

Differences of zero and ratios of one indicate equal measured rates; they are not sufficient proof of fairness.

| Attribute | Predicted approval-rate gap (percentage points) | Approval-rate ratio | Equalized-odds gap (percentage points) | Eligible parity / EO groups |
|---|---:|---:|---:|---:|
| Primary race | 35.13 | 0.473 | 25.88 | 5 / 5 |
| Sex | 3.88 | 0.937 | 3.51 | 2 / 2 |
| Ethnicity | 11.35 | 0.815 | 8.97 | 2 / 2 |
| Income band | 34.92 | 0.538 | 34.09 | 4 / 4 |

Among eligible primary-race groups, predicted approval rates range from **31.6% for American Indian or Alaska Native applicants** to **66.7% for Asian applicants**. These groups have 266 and 4,506 test records respectively. Among income bands, predicted approval rates range from **40.7% below $50,000** to **75.7% at $200,000 or more**. These are aggregate, unadjusted comparisons and do not identify the cause of the differences.

Parity summaries require known groups with at least **100 test records**. Equalized-odds summaries additionally require at least **20 historical approvals and 20 denials** per group. Unknown/not-applicable and small groups remain in [the detailed table](reports/fairness_by_group.csv) but are excluded from the corresponding summaries; exclusions are listed in [fairness_summary.json](reports/fairness_summary.json). Income uses fixed $50k/$100k/$200k boundaries, with missing income separate. Undefined rates remain missing rather than being reported as zero.

The audit shows disparities that warrant further investigation. It does **not** demonstrate that the model removes historical bias. Balanced class weights address outcome imbalance, not demographic fairness. Primary-race coding incompletely represents multiracial applicants, and no confidence intervals or causal analysis were performed; passing the sample-size cutoff does not establish statistical certainty.

![Group approval rates and historical-denial recall](reports/figures/fairness_groups.png)

## Most predictive features

Permutation importance shuffles each original feature in a **2,000-row validation sample** and measures the drop in ROC-AUC, averaged over three shuffles.

| Feature | Mean decrease in validation ROC-AUC |
|---|---:|
| Loan purpose (`loan_purpose`) | 0.0750 |
| Reporting agency/regulator (`agency_abbr`) | 0.0571 |
| Requested loan / annual income (`loan_to_income`) | 0.0511 |
| Applicant income (`applicant_income_000s`) | 0.0240 |
| County (`county_name`) | 0.0194 |

These features are associated with the model's predictions; the ranking does not establish causal drivers of lending decisions. Correlated inputs can share or mask importance. Standard deviations across shuffles are recorded in [feature_importance.csv](reports/feature_importance.csv); they are not confidence intervals. Loan-to-income here is **not debt-to-income**.

## Install

Use **Python 3.12** and run commands from the repository root:

```bash
git clone --branch complete-fair-lending-project https://github.com/Break-Through-Tech/Fair-Lending-1A-mortgage-approval-and-denial-prediction.git
cd Fair-Lending-1A-mortgage-approval-and-denial-prediction
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead. Dependencies are pinned to the versions used for the committed run. The project uses CPU models; no GPU is needed.

## Run the complete project

```bash
python -m fair_lending.train
```

The first run downloads the public [NY HMDA dataset](https://www.kaggle.com/datasets/jboysen/ny-home-mortgage) and caches `data/raw/ny_hmda_2015.csv`. No Kaggle credentials are required for this public download. If downloading is unavailable, download the CSV manually and supply its path:

```bash
python -m fair_lending.train --data /path/to/ny_hmda_2015.csv
```

Default settings: seed 42, 60/20/20 stratified train/validation/test split, 30,000 training rows for tuning, three stratified CV folds, three sampled configurations per non-dummy model, and two worker processes. Selected configurations are fitted on all training rows. All preprocessing is fitted inside training folds. Models are selected by validation ROC-AUC, followed by one global threshold selected on validation balanced accuracy; test data is used only for final evaluation.

To reproduce the committed run, use default arguments and a CSV matching the SHA-256 in [metrics.json](reports/metrics.json). Timing and generation timestamps vary by machine. Model files and downloaded data are ignored by Git.

A smaller functional run, with results kept separate from the full report:

```bash
python -m fair_lending.train --sample-rows 3000 --tuning-rows 1500 --search-iterations 1 --cv-folds 2 --output-dir reports_smoke --artifact-dir artifacts/smoke
```

For more extensive training-only search, increase `--search-iterations` and `--tuning-rows`. Reviewing this release's test results makes further development a new experiment; obtain a new independent evaluation dataset for future model selection.

## Notebook

[FairLending1A.ipynb](FairLending1A.ipynb) preserves the exploratory analysis and walks through the completed pipeline and report. After installing requirements, optionally install Jupyter (`python -m pip install jupyterlab`) and run `jupyter lab` from this repository. Open the notebook and choose **Run All**. The modeling section retrains by default. Setting `RETRAIN_MODELS = False` reuses an existing local model/report only after verifying the dataset fingerprint.

For Colab, clone this repository/branch into the runtime, change into the cloned directory, install `requirements.txt`, then open/run the notebook with that directory as the working directory. Opening just the notebook file from GitHub does not install its sibling Python modules.

## Input features and target

Approved = `action_taken` 1 or 2; denied = 3. Withdrawals, incomplete files, purchased loans, and preapproval-only decisions are excluded. Thus this version excludes four code-7 records that the earlier baseline included.

Raw continuous fields:

- `applicant_income_000s`, `loan_amount_000s`, `hud_median_family_income`
- `minority_population`, `population`, `tract_to_msamd_income`
- `number_of_1_to_4_family_units`, `number_of_owner_occupied_units`

Raw categorical fields (numeric codes are treated as categories):

- `agency_abbr`, `county_name`, `loan_type`, `loan_purpose`
- `property_type`, `owner_occupancy`, `lien_status`, `preapproval`

Two row-local ratios are derived: requested loan / annual applicant income, and requested loan / area median annual income. The first is **not debt-to-income**. Invalid numeric values become missing; median imputation is learned from training data. Missing categories are explicit; unseen categories are handled during inference. One-hot models log-transform and scale continuous fields; histogram boosting uses native categorical inputs.

Outcome-related fields (`purchaser_type`, `hoepa_status`, denial reasons, rate spread, action labels, edit status), identifiers, and applicant/co-applicant race, sex, and ethnicity are not predictors. Auditing uses primary applicant race, sex, ethnicity, and fixed income bands retained separately. Demographic exclusion does not eliminate proxies or establish fairness.

## Score new raw-format rows

After training:

```bash
python -m fair_lending.predict --input /path/to/applications.csv --output artifacts/predictions.csv
```

The input needs all 16 raw feature columns above, but does not require outcome labels or protected attributes. Output contains zero-based input row number, historical-approval score, threshold, and predicted historical class. Extra input columns are ignored. Missing required columns raise a clear error. Scores describe the learned historical pattern; they are not guaranteed calibrated probabilities or eligibility recommendations.

## Outputs

| Path | Contents |
|---|---|
| `reports/final_report.md` | Stakeholder summary, methods, evaluation, fairness findings, limitations, recommendations |
| `reports/model_card.md` | Intended use, evaluation, demographic scope, limitations |
| `reports/metrics.json` | Test metrics, split counts/hashes, dataset fingerprint, versions, chosen parameters |
| `reports/model_comparison.csv` | Validation comparison and selected thresholds |
| `reports/cv_*.csv` | Training-only cross-validation search results |
| `reports/fairness_by_group.csv` | Group counts, observed/predicted approval rates, TPR/FPR, denial recall, eligibility |
| `reports/fairness_summary.json` | Demographic parity differences/ratios, equalized odds differences, excluded groups |
| `reports/feature_importance.csv` | Validation permutation importance with shuffle standard deviations |
| `reports/figures/` | Model comparison, ROC/PR, confusion matrix, group rates, feature importance |
| `artifacts/model.joblib` | Locally generated pipeline, decision threshold, metadata; not checked into Git |

## Checks

```bash
python -m unittest discover -s tests -v
python -m compileall -q fair_lending
```

The implementation was verified with **11 passing regression tests**, **all 36 notebook code cells executed**, and a **100-row inference CLI check including an unseen county**. GitHub CI also passed for the implementation.

Tests guard against outcome/protected-feature leakage, incorrect label filtering, unit errors, preprocessing learned from test data, numeric encoding of nominal fields, overlapping splits, incorrect fairness calculations, and inference/serialization regressions. They use synthetic data and require no dataset download. GitHub Actions runs these checks on pushes and pull requests.

## Limitations and next steps

The implementation provides a reproducible research pipeline; the performance target and broader fairness goals remain unresolved.

1. **Improve the available evidence:** obtain appropriate predecision underwriting variables, including credit score, verified debt-to-income, and loan-to-value. This single-state 2015 dataset cannot establish present-day or nationwide performance.
2. **Validate generalization:** evaluate on independent later-year, other-state, and held-out-lender data. A stratified random split measures same-population performance. Once these test results have been reviewed, use new independent evaluation data for subsequent development.
3. **Extend the audit:** add uncertainty estimates and intersectional group analysis, review missing demographic reporting, and investigate both erroneous historical approvals and erroneous historical denials. Aggregate differences do not establish causation.
4. **Review calibration and decision costs:** scores are not guaranteed calibrated probabilities. The current global threshold optimizes balanced accuracy, not a stakeholder-defined cost function or demographic parity.
5. **Keep use within scope:** historical decisions may encode bias. Excluding protected attributes does not remove demographic proxies. The project does not provide an automated lending service, creditworthiness assessment, individual eligibility recommendation, or production monitoring system.

## References and acknowledgements

- [Project challenge and milestones](Challenge-Project-Overview.md)
- [Dataset: NY HMDA 2015](https://www.kaggle.com/datasets/jboysen/ny-home-mortgage)
- [CFPB historical HMDA record codes](https://files.consumerfinance.gov/hmda-historic-data-dictionaries/lar_record_codes.pdf)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [Fairlearn assessment metrics](https://fairlearn.org/main/user_guide/assessment/common_fairness_metrics.html)

Thanks to Break Through Tech AI Studio, AI4All, and the project advisors. No project license has been selected; the team and advisor should agree on one before adding license terms. Dataset terms are governed by the original source.
