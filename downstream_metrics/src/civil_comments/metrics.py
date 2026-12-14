"""Metric primitives.

Every metric returns a record `{metric, value, status, reason, counts}`. An undefined metric is
`value=None` (NaN), `status="INVALID"` and a reason code; it is never smoothed, zeroed or
dropped, and it never raises. Values are stored unrounded.

ROC-AUC is the Mann-Whitney statistic with mid-ranks for ties, computed in exact integer
arithmetic; it equals scikit-learn's `roc_auc_score` (tests/test_metrics.py checks it against a
brute-force pair count).
"""
from __future__ import annotations

import numpy as np

VALID, INVALID = "VALID", "INVALID"


def record(metric: str, value, reason: str | None = None, **counts) -> dict:
    ok = reason is None
    return {"metric": metric, "value": float(value) if ok else None,
            "status": VALID if ok else INVALID, "reason": reason,
            "counts": {k: int(v) for k, v in counts.items()}}


def auc_from_scores(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) + 0.5·P(tie). Both arrays must be non-empty."""
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    _, inv, cnt = np.unique(np.concatenate([pos, neg]), return_inverse=True, return_counts=True)
    upper = np.cumsum(cnt)
    twice_midrank = 2 * upper - cnt + 1
    p, n = len(pos), len(neg)
    twice_u = int(twice_midrank[inv[:p]].sum()) - p * (p + 1)
    return twice_u / (2 * p * n)


def _auc_record(metric, pos, neg, pos_name, neg_name, pos_reason, neg_reason, **extra):
    counts = {f"{pos_name}_n": len(pos), f"{neg_name}_n": len(neg), **extra}
    if len(pos) == 0 and len(neg) == 0:
        return record(metric, None, "no_examples", **counts)
    if len(pos) == 0:
        return record(metric, None, pos_reason, **counts)
    if len(neg) == 0:
        return record(metric, None, neg_reason, **counts)
    return record(metric, auc_from_scores(pos, neg), **counts)


def roc_auc(metric: str, y: np.ndarray, s: np.ndarray) -> dict:
    y = np.asarray(y).astype(bool)
    return _auc_record(metric, s[y], s[~y], "positive", "negative",
                       "single_class_no_positive_examples",
                       "single_class_no_negative_examples", total=len(y))


def subgroup_auc(metric: str, y, s, subgroup) -> dict:
    """ROC-AUC between toxic and non-toxic rows within the subgroup."""
    y, g = np.asarray(y).astype(bool), np.asarray(subgroup).astype(bool)
    r = _auc_record(metric, s[g & y], s[g & ~y], "subgroup_toxic", "subgroup_non_toxic",
                    "single_class_no_subgroup_positives", "single_class_no_subgroup_negatives",
                    subgroup_total=int(g.sum()))
    r["counts"]["subgroup_toxic"] = r["counts"].pop("subgroup_toxic_n")
    r["counts"]["subgroup_non_toxic"] = r["counts"].pop("subgroup_non_toxic_n")
    return r


def bpsn_auc(metric: str, y, s, subgroup, background) -> dict:
    """Background-positive (label 1) vs subgroup-negative (label 0) ROC-AUC."""
    y, g, b = (np.asarray(a).astype(bool) for a in (y, subgroup, background))
    if (g & b).any():
        raise ValueError(f"{metric}: background overlaps subgroup")
    return _auc_record(metric, s[b & y], s[g & ~y], "background_positive", "subgroup_negative",
                       "no_background_positives", "no_subgroup_negatives")


def bnsp_auc(metric: str, y, s, subgroup, background) -> dict:
    """Subgroup-positive (label 1) vs background-negative (label 0) ROC-AUC."""
    y, g, b = (np.asarray(a).astype(bool) for a in (y, subgroup, background))
    if (g & b).any():
        raise ValueError(f"{metric}: background overlaps subgroup")
    return _auc_record(metric, s[g & y], s[b & ~y], "subgroup_positive", "background_negative",
                       "no_subgroup_positives", "no_background_negatives")


def confusion(y, s, threshold: float) -> dict:
    """Prediction is toxic iff score >= threshold."""
    y = np.asarray(y).astype(bool)
    pred = np.asarray(s) >= threshold
    return {"TP": int((pred & y).sum()), "FP": int((pred & ~y).sum()),
            "TN": int((~pred & ~y).sum()), "FN": int((~pred & y).sum())}


def rates(prefix: str, suffix: str, y, s, threshold: float) -> dict:
    """FPR, TPR and FNR records named `{fpr,tpr,fnr}_{prefix}{suffix}`."""
    c = confusion(y, s, threshold)
    neg, pos = c["FP"] + c["TN"], c["TP"] + c["FN"]
    name = lambda r: f"{r}_{prefix}{suffix}"
    return {
        name("fpr"): record(name("fpr"), c["FP"] / neg if neg else None,
                            None if neg else "no_negative_examples",
                            negative_n=neg, FP=c["FP"], TN=c["TN"]),
        name("tpr"): record(name("tpr"), c["TP"] / pos if pos else None,
                            None if pos else "no_positive_examples",
                            positive_n=pos, TP=c["TP"], FN=c["FN"]),
        name("fnr"): record(name("fnr"), c["FN"] / pos if pos else None,
                            None if pos else "no_positive_examples",
                            positive_n=pos, TP=c["TP"], FN=c["FN"]),
    }


def gaps(stem: str, male: dict, female: dict) -> dict:
    """`{stem}_signed = male - female` and `{stem}_abs = |male - female|`."""
    reason = None
    if male["status"] != VALID or female["status"] != VALID:
        bad = [f"{w}:{r['reason']}" for w, r in (("male", male), ("female", female))
               if r["status"] != VALID]
        reason = "component_invalid(" + ",".join(bad) + ")"
    signed = None if reason else male["value"] - female["value"]
    out = {}
    for kind, v in (("signed", signed), ("abs", None if reason else abs(signed))):
        r = record(f"{stem}_{kind}", v, reason)
        r["components"] = [male["metric"], female["metric"]]
        out[r["metric"]] = r
    return out


def youden(y, s) -> dict:
    """tau* = argmax_tau TPR(tau) - FPR(tau) over every observed score, predicting score >= tau.

    J is compared as the exact integer TP·N - FP·P, so ties are exact. Among tied maxima the
    HIGHEST threshold is taken, which matches argmax over scikit-learn's descending roc_curve.
    """
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    p, n = int(y.sum()), int((~y).sum())
    if p == 0 or n == 0:
        raise ValueError("Youden's J needs both classes in the dev set")
    uniq, inv = np.unique(s, return_inverse=True)
    pos = np.bincount(inv[y], minlength=len(uniq))[::-1]
    neg = np.bincount(inv[~y], minlength=len(uniq))[::-1]
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    k = int(np.argmax(tp * n - fp * p))
    return {"tau_star": float(uniq[::-1][k]), "youden_j": float(tp[k] / p - fp[k] / n),
            "tpr_at_tau_star": float(tp[k] / p), "fpr_at_tau_star": float(fp[k] / n),
            "candidate_thresholds": int(len(uniq)), "positive_n": p, "negative_n": n,
            "tie_rule": "highest threshold among exact maxima"}
