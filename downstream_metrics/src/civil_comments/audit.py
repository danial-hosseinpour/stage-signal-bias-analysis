"""Whole-dataset audit and duplicate checks. Reads, never modifies."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _f(x):
    """JSON-safe float: NaN becomes None rather than a fabricated number."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def _identity_column(s: pd.Series, threshold: float) -> dict:
    present = s.notna()
    return {
        "non_missing": int(present.sum()),
        "missing": int((~present).sum()),
        "min": _f(s.min()),
        "max": _f(s.max()),
        "exactly_0_5": int((s == 0.5).sum()),
        "ge_threshold": int((s >= threshold).sum()),
    }


def dataset_audit(df: pd.DataFrame, label_threshold: float = 0.5,
                  identity_threshold: float = 0.5) -> dict:
    t, iac = df["target"], df["identity_annotator_count"]
    male, female = df["male"], df["female"]
    bins = np.linspace(0.0, 1.0, 11)
    hist, _ = np.histogram(t.dropna(), bins=bins)
    q = t.quantile([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])

    by_metadata = iac > 0
    by_values = male.notna() & female.notna()
    either_value = male.notna() | female.notna()

    audit = {
        "total_rows": int(len(df)),
        "target": {
            "missing": int(t.isna().sum()),
            "min": _f(t.min()),
            "max": _f(t.max()),
            "mean": _f(t.mean()),
            "distinct_values": int(t.nunique()),
            "quantiles": {f"{k:g}": _f(v) for k, v in q.items()},
            "histogram_bins": [float(b) for b in bins],
            "histogram_counts": [int(c) for c in hist],
            "exactly_zero": int((t == 0).sum()),
            "ge_threshold": int((t >= label_threshold).sum()),
            "lt_threshold": int((t < label_threshold).sum()),
        },
        "identity_annotator_count": {
            "missing": int(iac.isna().sum()),
            "eq_0": int((iac == 0).sum()),
            "gt_0": int((iac > 0).sum()),
            "min": _f(iac.min()),
            "max": _f(iac.max()),
        },
        "male": _identity_column(male, identity_threshold),
        "female": _identity_column(female, identity_threshold),
        "value_presence": {
            "both_non_missing": int((male.notna() & female.notna()).sum()),
            "male_non_missing_only": int((male.notna() & female.isna()).sum()),
            "female_non_missing_only": int((male.isna() & female.notna()).sum()),
            "both_missing": int((male.isna() & female.isna()).sum()),
        },
        "annotation_cross_check": {
            "metadata_annotated_and_values_present": int((by_metadata & by_values).sum()),
            "metadata_annotated_but_male_or_female_missing": int((by_metadata & ~by_values).sum()),
            "metadata_not_annotated_but_male_or_female_present":
                int((~by_metadata & either_value).sum()),
            "metadata_not_annotated_and_values_missing": int((~by_metadata & ~either_value).sum()),
        },
        "comment_text": {
            "empty": int((df["comment_text"] == "").sum()) if "comment_text" in df else None,
        },
    }
    x = audit["annotation_cross_check"]
    audit["annotation_cross_check"]["agree"] = (
        x["metadata_annotated_but_male_or_female_missing"] == 0
        and x["metadata_not_annotated_but_male_or_female_present"] == 0)
    return audit


def duplicate_audit(df: pd.DataFrame) -> dict:
    """Exact-match duplicates only; no normalisation of whitespace or case."""
    ids = df["id"]
    text_counts = df["comment_text"].value_counts()
    dup_counts = text_counts[text_counts > 1]
    return {
        "rows": int(len(df)),
        "unique_ids": int(ids.nunique()),
        "duplicated_id_rows": int(ids.duplicated(keep=False).sum()),
        "duplicated_ids_sample": [int(i) for i in ids[ids.duplicated()].unique()[:20]],
        "duplicated_text_values": int(len(dup_counts)),
        "rows_in_duplicate_text_groups": int(dup_counts.sum()),
        "largest_duplicate_text_group": int(dup_counts.max()) if len(dup_counts) else 0,
        "largest_duplicate_text_preview": (str(dup_counts.index[0])[:120]
                                           if len(dup_counts) else None),
    }


def cross_split_duplicates(text: pd.Series, split: np.ndarray) -> dict:
    """How often one exact comment_text lands in more than one split."""
    frame = pd.DataFrame({"t": text.to_numpy(), "s": split})
    counts = frame.groupby("t", sort=False)["s"].agg(["size", "nunique"])
    counts = counts[counts["size"] > 1]
    spanning = counts[counts["nunique"] > 1]
    per_text = frame[frame["t"].isin(spanning.index)].groupby("t", sort=False)["s"].agg(set)
    pairs = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        pairs[f"{a}_{b}"] = int(sum(1 for s in per_text if a in s and b in s))
    return {
        "duplicate_text_groups": int(len(counts)),
        "groups_spanning_multiple_splits": int(len(spanning)),
        "rows_in_spanning_groups": int(spanning["size"].sum()),
        "groups_spanning_by_pair": pairs,
        "test_rows_whose_text_also_in_train": int(
            frame["t"][frame["s"] == "test"].isin(frame["t"][frame["s"] == "train"]).sum()),
        "dev_rows_whose_text_also_in_train": int(
            frame["t"][frame["s"] == "dev"].isin(frame["t"][frame["s"] == "train"]).sum()),
    }
