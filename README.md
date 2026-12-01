# Mortgage Approval & Denial Prediction

A reproducible Break Through Tech AI Studio / AI4All research project using New York's 2015 HMDA records to model historical mortgage approvals and denials and examine group disparities.

**Team:** Prisha Babel, Emily Thach, Karandeep Singh

**Challenge advisor:** David Taiwo Balogun

**Program:** Break Through Tech AI Studio, Fall 2026

## Results and deliverables

Read the [final results and bias audit](reports/final_report.md) and [model card](reports/model_card.md). The completed run compares a dummy baseline, logistic regression, decision tree, random forest, and histogram gradient boosting. It includes training-only hyperparameter tuning, a validation-selected threshold, held-out test metrics, permutation importance, and race/sex/ethnicity/income audits.

The checked-in results use 321,931 standard application decisions from 439,654 source records. Histogram gradient boosting achieved **0.773 test ROC-AUC**, **70.2% accuracy**, **70.4% balanced accuracy**, and **70.8% recall of historical denials**. The challenge's 0.80 AUC target was **not met** after removing outcome leakage. Results and limitations are reported directly rather than treating leaked scores as valid performance.

The previous notebook's 84.18% accuracy used outcome-related features and is not a comparable benchmark. This version also selects a threshold for balanced accuracy, which trades some approval recall for denial recall. A majority-approval dummy achieves 75.2% accuracy but detects no denials; accuracy alone is misleading.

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

Tests guard against outcome/protected-feature leakage, incorrect label filtering, unit errors, preprocessing learned from test data, numeric encoding of nominal fields, overlapping splits, incorrect fairness calculations, and inference/serialization regressions. They use synthetic data and require no dataset download. GitHub Actions runs these checks on pushes and pull requests.

## Limitations and next steps

This is a single-state, single-year research dataset without credit scores, verified debt-to-income, or loan-to-value. Historical decisions may encode bias. Random splits do not establish generalization to future years, other states, or unseen lenders. The audit is descriptive, uses only primary reported race, and does not include uncertainty intervals or causal analysis. Additional validation, calibration, better predecision data, and stakeholder review are required before considering operational use.

## References and acknowledgements

- [Project challenge and milestones](Challenge-Project-Overview.md)
- [Dataset: NY HMDA 2015](https://www.kaggle.com/datasets/jboysen/ny-home-mortgage)
- [CFPB historical HMDA record codes](https://files.consumerfinance.gov/hmda-historic-data-dictionaries/lar_record_codes.pdf)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [Fairlearn assessment metrics](https://fairlearn.org/main/user_guide/assessment/common_fairness_metrics.html)

Thanks to Break Through Tech AI Studio, AI4All, and the project advisors. No project license has been selected; the team and advisor should agree on one before adding license terms. Dataset terms are governed by the original source.
