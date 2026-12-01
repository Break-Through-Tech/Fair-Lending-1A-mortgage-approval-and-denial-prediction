# Mortgage Approval & Denial Prediction: Results and Bias Audit

This research predicts historical institutional decisions. Historical approval does not establish creditworthiness or a deserved outcome.

## Executive findings

- Selected model: **hist_gradient_boosting**, ranked by 2015 validation ROC-AUC.
- **Independent 2016 temporal evaluation: ROC-AUC 0.814**, balanced accuracy 73.2%, denial recall 75.8%.
- Project AUC target ≥0.80: **met**, evaluated using **Independent 2016 New York temporal evaluation**.
- One global threshold, **0.77**, comes from 2015 validation balanced accuracy. It stays unchanged for 2016.
- Demographic disparities remain visible. Class balancing does not establish demographic fairness.

## Data and target

Training source: [Kaggle NY HMDA 2015](https://www.kaggle.com/datasets/jboysen/ny-home-mortgage). Source rows: 439,654. Standard application decisions: 321,931, including 242,234 approvals and 79,697 denials. Approved = action 1/2, denied = action 3. All other actions, including preapproval-only records, are excluded. Training CSV SHA-256: `1320022532c5985707464080d18d1341914fb9f2a6373db5bab4ea6c82d3d7c0`.

The official CFPB New York 2016 archive contains 477,313 rows. The same target definition retains 346,033 decisions. The pipeline freezes the 2015-trained model and validation-selected threshold before loading 2016 labels. No 2016 outcomes participate in feature choice, tuning, model selection, or threshold selection. CSV SHA-256: `fd92f418c1d2c2093048692737145c761877463c7bea34412486fae3371c968d`. `temporal_metrics.json` reports performance separately for seen and unseen lenders. The test becomes a reviewed evaluation after this release; later model changes require another independent test.

## Modeling and leakage controls

An explicit allowlist excludes purchaser type, HOEPA status, denial reasons, rate spread, edit status, action labels, and applicant/co-applicant race, sex, and ethnicity. Inputs include financial, application, geographic, and census context plus lender identity, which is known when submitting an application. Lender keys combine reporting agency with `respondent_id` and preserve leading zeros.

The lender encoder cross-fits training rows in five folds. Each training row's encoded value comes from other folds. Validation, test, inference, and unknown lenders use only fitted training information; unknown lenders receive the training outcome prior. The complete preprocessing/encoder/classifier pipeline participates in each outer CV fold. This adds a legitimate lender-policy signal, but can also reproduce historical institutional bias. It does not guarantee generalization to unseen institutions.

Continuous inputs receive training-fitted median imputation. One-hot models additionally apply log1p and scaling. Nominal numeric codes are categorical. Histogram boosting uses native categories plus the cross-fitted numerical lender encoding. Loan-to-income is loan amount divided by annual income, not verified debt-to-income.

The 2015 split is stratified 60/20/20 with seed 42: 193,158 training, 64,386 validation, and 64,387 historical holdout records. Training-only search uses 3 folds, 60,000 training rows, and up to 6 configurations per model. Chosen configurations are refitted on all training rows. Validation ROC-AUC selects the model; validation balanced accuracy selects the group-blind threshold.

## Model comparison on 2015 validation

| Model | Training CV AUC | Validation AUC | Validation balanced accuracy | Threshold |
|---|---:|---:|---:|---:|
| hist_gradient_boosting | 0.802 | 0.819 | 0.740 | 0.77 |
| random_forest | 0.802 | 0.818 | 0.741 | 0.74 |
| decision_tree | 0.775 | 0.792 | 0.721 | 0.76 |
| logistic_regression | 0.784 | 0.791 | 0.724 | 0.50 |
| dummy | Not estimable | 0.500 | 0.500 | 0.50 |

CV uses a smaller training sample than final refitting. Thresholds differ by candidate. Only the selected model and dummy are evaluated on the 2015 historical holdout. That holdout was already reviewed in version 1, so version 2 reports it for comparison rather than claiming a fresh independent test. The v1 result without lender identity was AUC 0.773; its original metadata is preserved under `history/v1/`.

![Validation comparison](figures/model_comparison.png)

## Independent 2016 temporal evaluation

| Metric | Selected model |
|---|---:|
| roc_auc | 0.8135 |
| accuracy | 0.7187 |
| balanced_accuracy | 0.7320 |
| macro_f1 | 0.6807 |
| approval_precision | 0.8992 |
| approval_recall | 0.7057 |
| denial_precision | 0.4574 |
| denial_recall | 0.7582 |


### Seen and unseen lenders

| 2016 lender segment | Rows | ROC-AUC |
|---|---:|---:|
| seen_lenders | 333,581 | 0.818 |
| unseen_lenders | 12,452 | 0.645 |

The unseen-lender AUC is substantially lower. Meeting the aggregate target does not establish reliable prediction for new institutions. The fallback remains the frozen training prior; no 2016 outcomes were used to repair or retune it.

![Evaluation ROC and precision-recall](temporal/figures/test_performance.png)

![Confusion matrix](temporal/figures/confusion_matrix.png)

## Bias audit for independent 2016 temporal evaluation

Positive label = historical approval. Demographic parity difference is the maximum minus minimum predicted approval rate. The ratio is minimum divided by maximum. Equalized-odds difference is the larger approval TPR or FPR gap. Smaller differences and ratios closer to one indicate closer rates, not proof of fairness.

| Attribute | Approval-rate gap | Approval-rate ratio | Equalized-odds gap | Eligible DP / EO groups |
|---|---:|---:|---:|---:|
| race | 0.317 | 0.498 | 0.211 | 5 / 5 |
| sex | 0.039 | 0.937 | 0.028 | 2 / 2 |
| ethnicity | 0.128 | 0.792 | 0.096 | 2 / 2 |
| income_band | 0.315 | 0.564 | 0.230 | 4 / 4 |

Parity summaries include known groups with at least 100 rows. Equalized-odds summaries additionally require at least 20 approvals and 20 denials. Unknown/not-applicable and small groups remain in detail tables with explicit eligibility flags; undefined rates stay missing. Income bands use fixed $50k/$100k/$200k boundaries. Race uses the primary reported race and incompletely represents multiracial applicants.

![Group rates](temporal/figures/fairness_groups.png)

These are aggregate descriptive comparisons without confidence intervals or causal identification. Geographic, income, census, and lender inputs can act as demographic proxies. Review both incorrect historical denials and approvals. Do not equate historical labels with deserved lending decisions.

## Interpretation

Validation permutation importance uses up to 2,000 rows and three shuffles. Top features: `lender_key`, `loan_to_income`, `loan_purpose`, `applicant_income_000s`, `agency_abbr`. Correlated inputs can share or mask importance. Standard deviations across shuffles are not confidence intervals. Associations do not establish causal drivers.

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
