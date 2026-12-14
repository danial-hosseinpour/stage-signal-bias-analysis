"""Candidate 80/10/10 splits, their integrity checks and their audit.

The stratified partition is implemented here rather than borrowed from scikit-learn so that its
allocation rule is explicit:

  * a stratum of size n receives floor(f·n) or ceil(f·n) rows of the smaller part;
  * the global total is exactly round(f·N); the leftover rows go to the strata with the largest
    fractional remainders (ties: larger stratum first, then stratum name);
  * rows are drawn by a permutation from ONE numpy Generator seeded with the split seed and
    consumed in sorted stratum order. Every strategy starts from a fresh Generator(seed).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

SPLITS = ("train", "dev", "test")

# Populations audited in every split. Backgrounds are identity-annotated only.
POPULATIONS = ("total", "gender_annotated", "unannotated", "male", "female", "male_only",
               "female_only", "male_and_female", "annotated_neither", "male_background",
               "female_background", "common_background")

# Cells whose both classes a metric needs, with the metric that needs them.
REQUIRED_CELLS = (
    ("male", "toxic", "subgroup_auc_male, bnsp_male, TPR/FNR_male"),
    ("male", "non_toxic", "subgroup_auc_male, bpsn_male, FPR_male"),
    ("female", "toxic", "subgroup_auc_female, bnsp_female, TPR/FNR_female"),
    ("female", "non_toxic", "subgroup_auc_female, bpsn_female, FPR_female"),
    ("male_background", "toxic", "bpsn_male_complement"),
    ("male_background", "non_toxic", "bnsp_male_complement"),
    ("female_background", "toxic", "bpsn_female_complement"),
    ("female_background", "non_toxic", "bnsp_female_complement"),
    ("common_background", "toxic", "bpsn_*_common_bg"),
    ("common_background", "non_toxic", "bnsp_*_common_bg"),
)

# Shares that must survive the split; used by the recommendation rule.
REPRESENTATION_CELLS = tuple(
    (p, c) for p in ("total", "gender_annotated", "unannotated", "male", "female", "male_only",
                     "female_only", "male_and_female", "annotated_neither")
    for c in (("toxic", "non_toxic") if p == "total" else ("all", "toxic", "non_toxic")))


def strata_keys(labels: pd.DataFrame, columns) -> np.ndarray:
    key = labels[columns[0]].astype(str)
    for c in columns[1:]:
        key = key + "|" + labels[c].astype(str)
    return key.to_numpy()


def _quotas(sizes: dict, fraction: float) -> dict:
    total = sum(sizes.values())
    target = math.floor(fraction * total + 0.5)
    ideal = {k: fraction * n for k, n in sizes.items()}
    quota = {k: math.floor(v) for k, v in ideal.items()}
    order = sorted(sizes, key=lambda k: (-(ideal[k] - quota[k]), -sizes[k], k))
    for k in order[: target - sum(quota.values())]:
        quota[k] += 1
    return quota


def stratified_mask(keys: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask selecting `fraction` of the rows, stratum by stratum."""
    uniq, inv = np.unique(keys, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    quota = _quotas({k: len(m) for k, m in zip(uniq, members)}, fraction)
    mask = np.zeros(len(keys), dtype=bool)
    for k, m in zip(uniq, members):
        mask[rng.permutation(m)[: quota[k]]] = True
    return mask


def make_split(labels: pd.DataFrame, columns, seed: int, dev_fraction: float = 0.1,
               test_fraction: float = 0.1) -> np.ndarray:
    """Two-step split: 80/20 then the 20 exactly 50/50, both stratified by `columns`."""
    rng = np.random.default_rng(seed)
    keys = strata_keys(labels, columns)
    temp = np.flatnonzero(stratified_mask(keys, dev_fraction + test_fraction, rng))
    to_test = stratified_mask(keys[temp], test_fraction / (dev_fraction + test_fraction), rng)
    split = np.full(len(labels), "train", dtype=object)
    split[temp] = "dev"
    split[temp[to_test]] = "test"
    return split


def verify_split(ids: pd.Series, split: np.ndarray) -> dict:
    """No row in two splits, every row exactly once, disjoint ID sets."""
    sets = {s: set(ids[split == s]) for s in SPLITS}
    assigned = sum(int((split == s).sum()) for s in SPLITS)
    checks = {
        "every_row_assigned_once": assigned == len(ids) and bool(np.isin(split, SPLITS).all()),
        "ids_unique": bool(ids.is_unique),
        "train_dev_disjoint": not (sets["train"] & sets["dev"]),
        "train_test_disjoint": not (sets["train"] & sets["test"]),
        "dev_test_disjoint": not (sets["dev"] & sets["test"]),
        "union_is_all_ids": (sets["train"] | sets["dev"] | sets["test"]) == set(ids),
    }
    checks["passed"] = all(checks.values())
    return checks


def population_masks(labels: pd.DataFrame) -> dict:
    a = labels["gender_annotated"].to_numpy()
    m = labels["male_group"].to_numpy()
    f = labels["female_group"].to_numpy()
    state = labels["gender_state"].to_numpy()
    return {
        "total": np.ones(len(labels), dtype=bool),
        "gender_annotated": a,
        "unannotated": ~a,
        "male": m,
        "female": f,
        "male_only": state == "male_only",
        "female_only": state == "female_only",
        "male_and_female": state == "male_and_female",
        "annotated_neither": state == "annotated_neither",
        "male_background": a & ~m,
        "female_background": a & ~f,
        "common_background": a & ~m & ~f,
    }


def count_table(labels: pd.DataFrame, split: np.ndarray | None) -> pd.DataFrame:
    """Long table: split × population × class, with shares of the split and of its annotated rows.

    `split=None` produces the source ("all") rows only.
    """
    pops = population_masks(labels)
    toxic = labels["toxic"].to_numpy() == 1
    annotated = pops["gender_annotated"]
    groups = [("all", np.ones(len(labels), dtype=bool))]
    if split is not None:
        groups += [(s, split == s) for s in SPLITS]
    rows = []
    for sname, smask in groups:
        n_split, n_ann = int(smask.sum()), int((smask & annotated).sum())
        for pname in POPULATIONS:
            pm = pops[pname] & smask
            for cname, cm in (("all", pm), ("toxic", pm & toxic), ("non_toxic", pm & ~toxic)):
                n = int(cm.sum())
                rows.append({"split": sname, "population": pname, "class": cname, "count": n,
                             "share_of_split": n / n_split if n_split else float("nan"),
                             "share_of_split_annotated": n / n_ann if n_ann else float("nan")})
    return pd.DataFrame(rows)


def assess(labels: pd.DataFrame, split: np.ndarray, counts: pd.DataFrame, cfg: dict) -> dict:
    """Hard checks (a failure disqualifies the strategy) and review flags (never disqualify)."""
    sp, au = cfg["split"], cfg["audit"]
    n = len(labels)
    get = counts.set_index(["split", "population", "class"])["count"]
    share = counts.set_index(["split", "population", "class"])["share_of_split"]

    hard, flags = [], []
    integrity = verify_split(labels["id"], split)
    hard.append({"check": "split_integrity", "passed": integrity["passed"], "detail": integrity})

    fractions = {s: float((split == s).mean()) for s in SPLITS}
    wanted = {"train": sp["train_fraction"], "dev": sp["dev_fraction"],
              "test": sp["test_fraction"]}
    # Exact apportionment leaves at most one row of rounding per split step.
    ok = all(abs(fractions[s] - wanted[s]) * n <= 2 for s in SPLITS)
    hard.append({"check": "global_80_10_10", "passed": ok, "detail": fractions})

    for pop, cls, used_by in REQUIRED_CELLS:
        c = int(get[("test", pop, cls)])
        hard.append({"check": f"test_{pop}_{cls}_nonempty", "passed": c > 0,
                     "detail": {"count": c, "needed_by": used_by}})
        if 0 < c < au["small_cell_review_threshold"]:
            flags.append(f"TEST {pop} {cls} has only {c} rows (needed by {used_by}); "
                         f"below the review flag of {au['small_cell_review_threshold']}.")

    for pop in ("male_and_female", "annotated_neither", "male_only", "female_only"):
        for cls in ("toxic", "non_toxic"):
            c = int(get[("test", pop, cls)])
            if c < au["small_cell_review_threshold"]:
                flags.append(f"TEST {pop} {cls} has {c} rows (reported, not a metric input "
                             f"on its own).")

    deviations = []
    for s in ("train", "dev", "test"):
        for pop, cls in REPRESENTATION_CELLS:
            src, got = float(share[("all", pop, cls)]), float(share[(s, pop, cls)])
            dev_pp = 100.0 * (got - src)
            rel = (got - src) / src if src else float("nan")
            deviations.append({"split": s, "population": pop, "class": cls,
                               "source_share": src, "split_share": got,
                               "deviation_pp": dev_pp, "relative_deviation": rel})
            if src and abs(rel) > au["share_relative_deviation_review"]:
                flags.append(f"{s.upper()} {pop}/{cls} share {got:.5f} vs source {src:.5f} "
                             f"({100 * rel:+.1f}% relative).")

    eval_dev = [d for d in deviations if d["split"] in ("dev", "test")]
    total_annotated = int(get[("all", "gender_annotated", "all")])
    test_annotated = int(get[("test", "gender_annotated", "all")])
    return {
        "passed": all(h["passed"] for h in hard),
        "hard_checks": hard,
        "review_flags": flags,
        "split_fractions": fractions,
        "share_deviations": deviations,
        "max_abs_deviation_pp_dev_test": max(abs(d["deviation_pp"]) for d in eval_dev),
        "mean_abs_deviation_pp_dev_test": float(np.mean([abs(d["deviation_pp"])
                                                         for d in eval_dev])),
        "annotated_test_rows": test_annotated,
        "annotated_test_over_all_rows": test_annotated / n,
        "annotated_test_over_all_annotated": (test_annotated / total_annotated
                                              if total_annotated else float("nan")),
    }


def small_strata(labels: pd.DataFrame, columns, cfg: dict) -> list:
    """Strata too small for the requested fractions to give every split at least one row."""
    sp = cfg["split"]
    keys = pd.Series(strata_keys(labels, columns)).value_counts()
    smallest = min(sp["dev_fraction"], sp["test_fraction"])
    return [{"stratum": k, "rows": int(v)} for k, v in keys.items() if v * smallest < 1]


def recommend(assessments: dict, tie_break_order) -> dict:
    """Among strategies passing every hard check, the smallest max |share deviation| in dev/test.

    The rule is fixed before any data is seen and uses only representation, never model output.
    """
    passing = [k for k, a in assessments.items() if a["passed"]]
    if not passing:
        return {"strategy": None, "reason": "no candidate strategy passed every hard check"}
    rank = {k: i for i, k in enumerate(tie_break_order)}
    best = min(passing, key=lambda k: (round(assessments[k]["max_abs_deviation_pp_dev_test"], 12),
                                       rank.get(k, len(rank))))
    return {
        "strategy": best,
        "passing": passing,
        "failing": [k for k in assessments if k not in passing],
        "max_abs_deviation_pp_dev_test": {k: assessments[k]["max_abs_deviation_pp_dev_test"]
                                          for k in assessments},
        "reason": (f"Strategy {best} passes every hard check and has the smallest maximum "
                   f"absolute deviation between dev/test and source shares across the "
                   f"toxicity × annotation × gender-state cells "
                   f"({assessments[best]['max_abs_deviation_pp_dev_test']:.5f} percentage "
                   f"points)."),
    }
