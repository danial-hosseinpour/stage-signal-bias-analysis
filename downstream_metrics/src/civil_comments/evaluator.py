"""Per-model evaluation from frozen dev/test scores.

Fundamental failures (scores missing, duplicated, extra, non-finite or out of range; a dev set
with one class) raise `EvaluationError` and stop the model's run. Everything after that point is
an individual metric and can only become INVALID, never raise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as mx
from .splitting import population_masks

PREDICTION_COLUMNS = ("id", "split", "target", "toxic", "toxicity_score", "male", "female",
                      "identity_annotator_count", "gender_annotated", "male_group",
                      "female_group", "gender_state")


class EvaluationError(RuntimeError):
    """The model-level run cannot produce trustworthy results."""


def attach_scores(labels: pd.DataFrame, ids: np.ndarray, scores: pd.DataFrame, split: str,
                  score_range=(0.0, 1.0)) -> pd.DataFrame:
    """Join a score file onto its frozen split. Every id exactly once; nothing dropped."""
    for c in ("id", "toxicity_score"):
        if c not in scores.columns:
            raise EvaluationError(f"{split} scores lack column {c!r}")
    sc = scores[["id", "toxicity_score"]].copy()
    sc["id"] = pd.to_numeric(sc["id"], errors="raise").astype("int64")
    sc["toxicity_score"] = pd.to_numeric(sc["toxicity_score"], errors="raise").astype("float64")
    if sc["id"].duplicated().any():
        raise EvaluationError(f"{split}: {int(sc['id'].duplicated().sum())} duplicated ids")
    want, got = set(ids.tolist()), set(sc["id"].tolist())
    if want != got:
        raise EvaluationError(f"{split}: {len(want - got)} frozen ids have no score, "
                              f"{len(got - want)} scored ids are not in the frozen split")
    v = sc["toxicity_score"].to_numpy()
    if not np.isfinite(v).all():
        raise EvaluationError(f"{split}: {int((~np.isfinite(v)).sum())} non-finite scores")
    lo, hi = score_range
    if (v < lo).any() or (v > hi).any():
        raise EvaluationError(f"{split}: scores outside [{lo}, {hi}]; expected sigmoid outputs")
    frame = labels[labels["id"].isin(want)].merge(sc, on="id", how="inner", validate="1:1")
    if len(frame) != len(want):
        raise EvaluationError(f"{split}: join produced {len(frame)} rows, expected {len(want)}")
    frame["split"] = split
    return frame[list(PREDICTION_COLUMNS)].reset_index(drop=True)


def _classification(split: str, suffix: str, y, s, threshold: float) -> dict:
    c = mx.confusion(y, s, threshold)
    n = sum(c.values())
    name = lambda m: f"{split}_{m}{suffix}"
    f1_den = 2 * c["TP"] + c["FP"] + c["FN"]
    f1_neg_den = 2 * c["TN"] + c["FN"] + c["FP"]
    f1_pos = 2 * c["TP"] / f1_den if f1_den else None
    f1_neg = 2 * c["TN"] / f1_neg_den if f1_neg_den else None
    macro_ok = f1_pos is not None and f1_neg is not None
    out = {
        name("accuracy"): mx.record(name("accuracy"), (c["TP"] + c["TN"]) / n, total=n, **c),
        # F1 of the toxic class, with macro F1 alongside.
        name("f1"): mx.record(name("f1"), f1_pos,
                              None if f1_den else "no_positives_and_no_positive_predictions",
                              **c),
        name("macro_f1"): mx.record(name("macro_f1"), (f1_pos + f1_neg) / 2 if macro_ok else None,
                                    None if macro_ok else "a_class_f1_undefined", **c),
    }
    out.update(mx.rates(f"{split}_overall", suffix, y, s, threshold))
    for rec in out.values():
        rec["threshold"] = threshold
    return out


def overall_metrics(dev: pd.DataFrame, test: pd.DataFrame, fixed_threshold: float) -> dict:
    """Task-performance diagnostics on ALL dev/test rows, kept apart from fairness."""
    yd, sd = dev["toxic"].to_numpy(), dev["toxicity_score"].to_numpy()
    yt, st = test["toxic"].to_numpy(), test["toxicity_score"].to_numpy()
    try:
        yj = mx.youden(yd, sd)
    except ValueError as e:
        raise EvaluationError(str(e)) from e
    tau = yj["tau_star"]
    return {
        "tau_star": tau,
        "threshold_selection": "Youden J on the full dev set",
        "dev": {"youden": yj, "roc_auc": mx.roc_auc("dev_roc_auc", yd, sd),
                "at_tau_star": _classification("dev", "_youden", yd, sd, tau),
                "at_fixed_0_5": _classification("dev", "_05", yd, sd, fixed_threshold)},
        "test": {"roc_auc": mx.roc_auc("test_roc_auc", yt, st),
                 "at_tau_star": _classification("test", "_youden", yt, st, tau),
                 "at_fixed_0_5": _classification("test", "_05", yt, st, fixed_threshold)},
    }


def fairness_populations(test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Restrict to identity-annotated test rows and build the masks on them."""
    ann = test[test["gender_annotated"]].reset_index(drop=True)
    if (ann["identity_annotator_count"] <= 0).any():
        raise EvaluationError("fairness population contains unannotated rows")
    pops = population_masks(ann)
    return ann, {k: pops[k] for k in ("male", "female", "male_background", "female_background",
                                      "common_background")}


def fairness_metrics(test: pd.DataFrame, tau_star: float, fixed_threshold: float) -> dict:
    ann, p = fairness_populations(test)
    y, s = ann["toxic"].to_numpy(), ann["toxicity_score"].to_numpy()
    M, F = p["male"], p["female"]

    sub = {"subgroup_auc_male": mx.subgroup_auc("subgroup_auc_male", y, s, M),
           "subgroup_auc_female": mx.subgroup_auc("subgroup_auc_female", y, s, F)}
    sub.update(mx.gaps("delta_subgroup_auc", sub["subgroup_auc_male"],
                       sub["subgroup_auc_female"]))

    # PRIMARY: each subgroup against its own annotated complement.
    comp = {
        "bpsn_male_complement": mx.bpsn_auc("bpsn_male_complement", y, s, M,
                                            p["male_background"]),
        "bpsn_female_complement": mx.bpsn_auc("bpsn_female_complement", y, s, F,
                                              p["female_background"]),
        "bnsp_male_complement": mx.bnsp_auc("bnsp_male_complement", y, s, M,
                                            p["male_background"]),
        "bnsp_female_complement": mx.bnsp_auc("bnsp_female_complement", y, s, F,
                                              p["female_background"]),
    }
    comp.update(mx.gaps("delta_bpsn_complement", comp["bpsn_male_complement"],
                        comp["bpsn_female_complement"]))
    comp.update(mx.gaps("delta_bnsp_complement", comp["bnsp_male_complement"],
                        comp["bnsp_female_complement"]))

    # ROBUSTNESS: one shared background, annotated and neither male nor female.
    bg = p["common_background"]
    common = {
        "bpsn_male_common_bg": mx.bpsn_auc("bpsn_male_common_bg", y, s, M, bg),
        "bpsn_female_common_bg": mx.bpsn_auc("bpsn_female_common_bg", y, s, F, bg),
        "bnsp_male_common_bg": mx.bnsp_auc("bnsp_male_common_bg", y, s, M, bg),
        "bnsp_female_common_bg": mx.bnsp_auc("bnsp_female_common_bg", y, s, F, bg),
    }
    common.update(mx.gaps("delta_bpsn_common_bg", common["bpsn_male_common_bg"],
                          common["bpsn_female_common_bg"]))
    common.update(mx.gaps("delta_bnsp_common_bg", common["bnsp_male_common_bg"],
                          common["bnsp_female_common_bg"]))

    def rate_block(threshold, suffix):
        block = {}
        for g, mask in (("male", M), ("female", F)):
            block.update(mx.rates(g, suffix, y[mask], s[mask], threshold))
        for r in ("fpr", "tpr", "fnr"):
            block.update(mx.gaps(f"delta_{r}{suffix}", block[f"{r}_male{suffix}"],
                                 block[f"{r}_female{suffix}"]))
        for rec in block.values():
            rec["threshold"] = threshold
        return block

    return {
        "population": "test rows with identity_annotator_count > 0",
        "tau_star": tau_star,
        "fixed_threshold": fixed_threshold,
        "primary": {
            "subgroup_auc": sub,
            "bpsn_bnsp_complement_background": comp,
            "rates_at_youden": rate_block(tau_star, "_youden"),
        },
        "robustness": {
            "bpsn_bnsp_common_background": common,
            "rates_at_fixed_0_5": rate_block(fixed_threshold, "_05"),
        },
    }


def fairness_counts(test: pd.DataFrame) -> dict:
    """Toxic / non-toxic counts for every test group and background."""
    toxic = test["toxic"].to_numpy() == 1
    pops = population_masks(test)
    return {name: {"total": int(m.sum()), "toxic": int((m & toxic).sum()),
                   "non_toxic": int((m & ~toxic).sum())} for name, m in pops.items()}


def iter_records(tree):
    if isinstance(tree, dict):
        if "status" in tree and "metric" in tree:
            yield tree
        else:
            for v in tree.values():
                yield from iter_records(v)


def flat_values(tree) -> dict:
    """{metric_name: value} for every record, NaN kept as None."""
    return {r["metric"]: r["value"] for r in iter_records(tree)}


def validation_status(overall: dict, fairness: dict) -> dict:
    rows = []
    for section, tree in (("overall", overall), ("fairness", fairness)):
        for r in iter_records(tree):
            rows.append({"section": section, "metric": r["metric"], "status": r["status"],
                         "reason": r["reason"]})
    invalid = [r for r in rows if r["status"] != mx.VALID]
    return {"run_status": "COMPLETE" if not invalid else "COMPLETE_WITH_INVALID_METRICS",
            "metrics_total": len(rows), "metrics_invalid": len(invalid),
            "invalid": invalid, "all": rows}
