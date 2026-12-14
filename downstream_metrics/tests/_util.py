import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd


def synthetic_train(n=20000, seed=0, annotated_share=0.22) -> pd.DataFrame:
    """A train.csv-shaped frame: NaN identities when unannotated, 0.5 ties, both-gender rows,
    duplicate texts, and texts that pandas would misread as missing ("NA", "null")."""
    rng = np.random.default_rng(seed)
    annotated = rng.random(n) < annotated_share
    target = np.where(rng.random(n) < 0.08, rng.uniform(0.5, 1.0, n), rng.uniform(0.0, 0.5, n))
    target[rng.random(n) < 0.5] = 0.0
    grid = np.array([0.0, 0.0, 0.0, 0.0, 0.1, 0.25, 0.5, 0.6, 0.75, 1.0])
    male = np.where(annotated, rng.choice(grid, n), np.nan)
    female = np.where(annotated, rng.choice(grid, n), np.nan)
    iac = np.where(annotated, rng.integers(4, 11, n), 0).astype(float)
    text = np.array([f"comment {i}" for i in range(n)], dtype=object)
    text[rng.choice(n, n // 50, replace=False)] = "duplicate text"
    text[1], text[2] = "NA", "null"
    return pd.DataFrame({"id": np.arange(1_000_000, 1_000_000 + n), "target": target,
                         "comment_text": text, "severe_toxicity": 0.0, "male": male,
                         "female": female, "identity_annotator_count": iac})


def write_csv(df: pd.DataFrame, directory: str, name="train.csv") -> str:
    path = os.path.join(directory, name)
    df.to_csv(path, index=False)
    return path


def labels(df: pd.DataFrame) -> pd.DataFrame:
    from civil_comments.dataset import derive_labels
    return derive_labels(df)


def tempdir():
    return tempfile.TemporaryDirectory()
