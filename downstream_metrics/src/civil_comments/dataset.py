"""Loading train.csv and deriving the study's labels.

Missing identity values stay NaN. Membership is decided by `identity_annotator_count > 0` and
`value >= 0.5`; a NaN value is never read as 0.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("id", "target", "comment_text", "male", "female", "identity_annotator_count")
NUMERIC_COLUMNS = ("target", "male", "female", "identity_annotator_count")

GENDER_STATES = ("unannotated", "annotated_neither", "male_only", "female_only",
                 "male_and_female")
# Annotated by metadata but male/female missing. Its gender membership is unknowable, so any
# such row blocks the freeze.
INCONSISTENT_STATE = "annotated_values_missing"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_train(path: str, with_text: bool = True) -> pd.DataFrame:
    """Read the required columns of train.csv, in file order, without altering any value.

    Only an empty numeric field is missing. `comment_text` keeps its literal content, so a comment
    reading "NA" or "null" is not turned into NaN.
    """
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"{path} lacks required columns {missing}")
    cols = [c for c in REQUIRED_COLUMNS if with_text or c != "comment_text"]
    df = pd.read_csv(path, usecols=cols, keep_default_na=False,
                     na_values={c: [""] for c in ("id",) + NUMERIC_COLUMNS},
                     dtype={"comment_text": str} if with_text else None)
    for c in NUMERIC_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="raise").astype("float64")
    if df["id"].isna().any():
        raise ValueError(f"{int(df['id'].isna().sum())} rows have no id")
    df["id"] = pd.to_numeric(df["id"], errors="raise").astype("int64")
    return df[cols]


def derive_labels(df: pd.DataFrame, label_threshold: float = 0.5,
                  identity_threshold: float = 0.5) -> pd.DataFrame:
    """Add toxic, gender_annotated, male_group, female_group and gender_state.

    Raises if a label the split depends on is itself missing; the audit reports those counts
    first.
    """
    if df["target"].isna().any():
        raise ValueError(f"{int(df['target'].isna().sum())} rows have no toxicity target")
    if df["identity_annotator_count"].isna().any():
        raise ValueError(f"{int(df['identity_annotator_count'].isna().sum())} rows have no "
                         f"identity_annotator_count")
    out = df.copy()
    out["toxic"] = (out["target"] >= label_threshold).astype("int8")
    annotated = out["identity_annotator_count"] > 0
    out["gender_annotated"] = annotated
    # NaN >= 0.5 is False, but membership additionally requires annotation, so an unannotated
    # row can never be a member however its (stray) values read.
    out["male_group"] = annotated & (out["male"] >= identity_threshold)
    out["female_group"] = annotated & (out["female"] >= identity_threshold)
    values_missing = annotated & (out["male"].isna() | out["female"].isna())
    m, f = out["male_group"], out["female_group"]
    out["gender_state"] = np.select(
        [~annotated, values_missing, m & f, m & ~f, f & ~m],
        ["unannotated", INCONSISTENT_STATE, "male_and_female", "male_only", "female_only"],
        default="annotated_neither")
    return out
