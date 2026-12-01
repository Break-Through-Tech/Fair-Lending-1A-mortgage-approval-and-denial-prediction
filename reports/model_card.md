# Model Card

Model: **hist_gradient_boosting**. Positive class: historical approval.

Evaluation: **Independent 2016 temporal evaluation**; AUC **0.814**, denial recall **0.758**, threshold **0.77**.

Intended use: education, research, and descriptive auditing of historical New York lending decisions. Inputs include lender identity encoded with training-only cross-fitting. Unknown lenders use the training prior. Race, sex, and ethnicity remain outside predictive inputs; location and lender can still act as proxies.

Limitations: old single-state data, missing underwriting factors, historically biased labels, limited unseen-lender evidence, and no causal or probability-calibration guarantees. The 2015 holdout was previously reviewed. The 2016 evaluation follows frozen model selection; future development needs new independent evaluation.

Read [the full audit](final_report.md), `temporal_metrics.json`, and group detail tables. Automated lending, creditworthiness assessment, and individual eligibility advice are outside scope.

**Observed unseen-lender limitation:** ROC-AUC 0.645 on 12,452 2016 records. Aggregate target attainment does not establish reliable generalization to new institutions.
