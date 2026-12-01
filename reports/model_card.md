# Model Card

Model: **hist_gradient_boosting**. Positive label: historical approval.

**Intended use:** research, education, and descriptive auditing of New York 2015 HMDA decisions.

**Out of scope:** creditworthiness assessment, automated lending, individual eligibility recommendations, or claims about present-day lending outcomes.

**Test evaluation:** AUC 0.773; denial recall 0.708; approval recall 0.700; threshold 0.51.

**Sensitive attributes:** primary applicant race, sex, ethnicity, and income bands are audited. Race, sex, and ethnicity are not input features. Location and census inputs can still act as proxies.

**Limitations:** old single-state data, historical labels, missing underwriting factors, random rather than temporal/lender holdouts, and no causal or calibration guarantees. Read [the full audit](final_report.md) and `fairness_by_group.csv` before interpreting scores.
