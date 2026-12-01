# Presenter notes

## Slide 1

Introduce the research question: how well can we reproduce historical mortgage decisions, and how do predictions and errors vary across demographic groups? The study uses public HMDA data and does not establish creditworthiness. Presenters: Prisha Babel, Emily Thach, Karandeep Singh. Sources: reports/metrics.json, https://www.consumerfinance.gov/data-research/hmda/historic-data/.

## Slide 2

Explain that the target represents historical decisions made by institutions. The project aims to predict those recorded decisions and reveal descriptive disparities. Historical approval is not a repayment label. Protected attributes remain separate for auditing, although lender identity, income, and geography can act as proxies. We examine standard applications only. Source: reports/final_report.md.

## Slide 3

The 2015 source contains 439,654 records. We retain codes 1 and 2 as approved and code 3 as denied. Withdrawals, incomplete files, purchased loans, and preapproval-only outcomes are excluded. About three quarters are approvals. The 2016 evaluation applies the same definition and includes 346,033 decisions. Sources: reports/metrics.json, reports/temporal_metrics.json.

## Slide 4

The initial baseline included purchaser information that reveals loan origination or sale. We exclude outcome-related fields and use a feature allowlist. Every learned preprocessing step lives inside the training pipeline and each outer CV fold. Lender identity is available at application time. Its target encoding uses five-fold cross-fitting on training rows; unseen lenders receive the training outcome prior. This can reproduce lender bias and is audited, rather than assumed fair. Sources: fair_lending/data.py, fair_lending/modeling.py, https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html.

## Slide 5

The same 2015 train/validation/test row assignments as version 1 remain for comparability. Because version 1's holdout score was already inspected, version 2 labels it as a previously reviewed historical holdout. Hyperparameter search uses 60,000 training rows and 6 configurations per model, with 3-fold outer CV. The selected configuration fits all training rows. Validation chooses the model and one global threshold. Only then does the pipeline load 2016 labels. The 2016 evaluation is never used for retuning. Sources: reports/metrics.json, reports/temporal_metrics.json.

## Slide 6

Compare candidates by validation ROC-AUC. The dummy predicts the training prior and supplies a baseline of 0.5 AUC. This slide shows validation results after training-only tuning and full-training refits, not test scores for all models. Class weights address outcome imbalance. They do not guarantee demographic fairness. Sources: reports/model_comparison.csv.

## Slide 7

The selected model is hist_gradient_boosting. It was trained on 2015 training rows, selected on 2015 validation, and evaluated once on the separate 2016 archive. The global threshold is 0.77. It trades errors across the historical outcome classes to optimize validation balanced accuracy. The 0.80 AUC target is met on this independent temporal evaluation. Scores are not guaranteed calibrated probabilities. Source: reports/temporal_metrics.json.

## Slide 8

Rows show historical labels and columns show the frozen model's predicted labels at threshold 0.77. Read errors as disagreements with historical decisions, not as proven mistakes about creditworthiness. The predicted-denial group includes historically approved applications, while some historical denials are predicted approved. These tradeoffs matter when interpreting accuracy and denial recall. Sources: reports/temporal_metrics.json.

## Slide 9

Demographic parity difference is the maximum minus minimum predicted approval rate across eligible groups. Equalized-odds difference is the larger gap in approval TPR or FPR. The chart shows rate differences in percentage points. Known groups need at least 100 rows for parity; equalized odds additionally needs 20 approvals and 20 denials per group. Unknown and small groups remain visible in detail tables but do not enter the summaries. No causal interpretation or confidence intervals are provided. Sources: reports/temporal_fairness_summary.json and reports/temporal_fairness_by_group.csv.

## Slide 10

Permutation importance shuffles each original input in a validation-only sample of at most 2,000 rows, with three repetitions. The chart shows the average decrease in validation ROC-AUC for the leading six features. Lender history can be predictive because institutions follow different policies, including potentially biased ones. Correlated features can share importance. The ranking does not establish causation or justify a lending decision. Source: reports/feature_importance.csv.

## Slide 11

The temporal dataset contains both lenders seen in 2015 training and lenders absent from training. Unknown lenders receive the training prior for the lender feature. Overall AUC conceals substantially weaker generalization for this smaller segment. No 2016 label was used to adjust the fallback or refit the model. This limitation should remain visible even though the aggregate AUC target is met. Source: reports/temporal_metrics.json, lender_segments.

## Slide 12

Even a separate 2016 evaluation does not establish current performance: both datasets are old and cover one state. HMDA lacks important underwriting variables including credit score, verified debt-to-income, and loan-to-value. Lender identity and location can proxy for demographics. Future evaluation should include later years, other regions, and held-out institutions. Unknown-lender segment counts and scores are in temporal_metrics.json. The audit uses primary race and lacks intersectional uncertainty estimates. Source: reports/model_card.md.

## Slide 13

The repository contains the complete research code, notebook, reports, model card, this presentation, and speaker notes. Regenerate the run with python -m fair_lending.train. The data and trained artifact regenerate locally and are excluded from Git. The team should review and merge the final PR, assign presenters, rehearse, and deliver the presentation. Delivery is a human milestone and must remain open on the project board until it occurs. Sources: README.md, docs/delivery_checklist.md, docs/project_board.json.
