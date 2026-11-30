"""Descriptive group metrics against historical decisions, not creditworthiness."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def classification_metrics(target, probabilities, threshold=0.5):
    target = np.asarray(target, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(target, probabilities)) if len(np.unique(target)) == 2 else None,
        "accuracy": float(accuracy_score(target, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(target, predicted)),
        "macro_f1": float(f1_score(target, predicted, average="macro", zero_division=0)),
        "approval_precision": float(precision_score(target, predicted, zero_division=0)),
        "approval_recall": float(recall_score(target, predicted, zero_division=0)),
        "denial_precision": float(precision_score(target, predicted, pos_label=0, zero_division=0)),
        "denial_recall": float(recall_score(target, predicted, pos_label=0, zero_division=0)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "threshold": float(threshold),
    }


def audit_groups(target, probabilities, groups, threshold, min_group_size=100, min_outcome_size=20):
    """Return per-group rates and max-minus-min gaps across eligible known groups.

    Demographic parity: predicted approval rate gap and min/max rate ratio.
    Equalized odds: max(approval TPR gap, approval FPR gap).
    Undefined rates stay missing; small and unknown groups remain visible in
    tables but are excluded from summaries using explicit eligibility columns.
    """
    target = np.asarray(target, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = (probabilities >= threshold).astype(int)
    if len(target) != len(groups) or len(probabilities) != len(groups):
        raise ValueError("Targets, predictions, and demographic groups must have the same length")
    rows = []
    summaries = {}
    for attribute in groups.columns:
        values = groups[attribute].fillna("Not reported").astype(str).to_numpy()
        for group in sorted(set(values)):
            mask = values == group
            actual = target[mask]
            guess = predicted[mask]
            tn, fp, fn, tp = confusion_matrix(actual, guess, labels=[0, 1]).ravel()
            approved, denied = int(tp + fn), int(tn + fp)
            known = group not in {"Not reported", "Not applicable"}
            rows.append({
                "attribute": attribute, "group": group, "count": int(mask.sum()),
                "approved_count": approved, "denied_count": denied,
                "observed_approval_rate": float(actual.mean()),
                "predicted_approval_rate": float(guess.mean()),
                "approval_tpr": float(tp / approved) if approved else np.nan,
                "approval_fpr": float(fp / denied) if denied else np.nan,
                "denial_recall": float(tn / denied) if denied else np.nan,
                "accuracy": float((actual == guess).mean()),
                "eligible_for_dp": bool(known and mask.sum() >= min_group_size),
                "eligible_for_eo": bool(known and mask.sum() >= min_group_size
                                        and min(approved, denied) >= min_outcome_size),
            })
        table = pd.DataFrame([row for row in rows if row["attribute"] == attribute])
        dp = table[table["eligible_for_dp"]]
        eo = table[table["eligible_for_eo"]]
        dp_gap = dp["predicted_approval_rate"].max() - dp["predicted_approval_rate"].min()
        max_rate = dp["predicted_approval_rate"].max()
        summaries[attribute] = {
            "demographic_parity_difference": float(dp_gap) if len(dp) >= 2 else None,
            "demographic_parity_ratio": float(dp["predicted_approval_rate"].min() / max_rate)
            if len(dp) >= 2 and max_rate > 0 else None,
            "equalized_odds_difference": float(max(
                eo["approval_tpr"].max() - eo["approval_tpr"].min(),
                eo["approval_fpr"].max() - eo["approval_fpr"].min(),
            )) if len(eo) >= 2 else None,
            "eligible_dp_groups": int(len(dp)), "eligible_eo_groups": int(len(eo)),
            "excluded_dp_groups": table.loc[~table["eligible_for_dp"], "group"].tolist(),
            "excluded_eo_groups": table.loc[~table["eligible_for_eo"], "group"].tolist(),
        }
    return pd.DataFrame(rows), summaries
