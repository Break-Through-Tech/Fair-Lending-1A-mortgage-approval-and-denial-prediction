# Mortgage Approval & Denial Prediction

Break Through Tech AI Studio — Fall 2026

Prisha Babel · Emily Thach · Karandeep Singh

---

## 1. Problem and scope

Predict historical mortgage application decisions and make model behavior and demographic disparities visible. This is research on New York's 2015 HMDA records, not an automated lending service.

---

## 2. Data and target

- 439,654 source rows; 321,931 standard application decisions.
- Approved: originated or approved but not accepted. Denied: standard application denial.
- Withdrawals, incomplete files, purchased loans, and preapproval-only decisions excluded.
- Protected demographics retained separately for auditing.

---

## 3. Reliable evaluation

- Removed outcome leakage: purchaser type, denial reasons, HOEPA status, and other postdecision fields.
- Training-only preprocessing and CV; 60/20/20 train/validation/test split.
- Compared dummy, logistic regression, decision tree, random forest, and gradient boosting.
- Selected by validation AUC, then chose one global threshold by validation balanced accuracy.

---

## 4. Results

- Selected: **hist_gradient_boosting**.
- Test AUC: **0.773**; balanced accuracy: **70.4%**.
- Denial recall: **70.8%**; approval recall: **70.0%**.
- AUC target ≥0.80: **not met**.
- Accuracy alone obscures the cost of missing denied applications.

![Model comparison](figures/model_comparison.png)

---

## 5. Bias audit

- Assessed primary race, sex, ethnicity, and income bands.
- Reported approval-rate differences/ratios, equalized-odds differences, and group error rates.
- Unknown and small groups remain in detail tables with explicit summary exclusions.
- Historical labels can encode bias; removing protected inputs does not eliminate proxies.

- race: predicted-approval gap 0.351; equalized-odds gap 0.259.
- sex: predicted-approval gap 0.039; equalized-odds gap 0.035.
- ethnicity: predicted-approval gap 0.114; equalized-odds gap 0.090.
- income_band: predicted-approval gap 0.349; equalized-odds gap 0.341.

---

## 6. Interpretation and limitations

- Validation permutation importance identifies associations, not causal drivers.
- Missing credit score, verified debt-to-income, and loan-to-value constrain conclusions.
- Old single-state data and random splits do not establish future-year or unseen-lender performance.
- Group rates are descriptive estimates without uncertainty intervals.

---

## 7. Recommendations and handoff

- Obtain richer predecision data and independent temporal/lender evaluation sets.
- Review group errors and calibration with domain stakeholders before operational consideration.
- Reproduce with `python -m fair_lending.train`; inspect `final_report.md` and `model_card.md`.
- Package includes inference CLI, pinned dependencies, tests, and GitHub Actions.
