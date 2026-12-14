"""The frozen split. Written once; every model reads it through `load`.

`splits/{train,dev,test}_ids.csv` hold the ids in train.csv file order. `split_manifest.json`
records how they were made and the sha256 of each file, which `load` re-checks every time, so a
hand-edited or regenerated split is detected.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .dataset import sha256
from .io_utils import atomic_write_frame, atomic_write_json, read_json
from .splitting import SPLITS

MANIFEST = "split_manifest.json"


class FrozenSplitError(RuntimeError):
    pass


def id_path(root: str, split: str) -> str:
    return os.path.join(root, f"{split}_ids.csv")


def exists(root: str) -> bool:
    return os.path.exists(os.path.join(root, MANIFEST)) or any(
        os.path.exists(id_path(root, s)) for s in SPLITS)


def write(root: str, ids: pd.Series, split: np.ndarray, manifest: dict) -> dict:
    if exists(root):
        raise FrozenSplitError(f"{root} already holds a frozen split; it is never regenerated "
                               f"Move it aside first if it must be replaced.")
    os.makedirs(root, exist_ok=True)
    hashes = {}
    for s in SPLITS:
        p = id_path(root, s)
        atomic_write_frame(p, pd.DataFrame({"id": ids[split == s].to_numpy()}))
        hashes[s] = sha256(p)
    manifest = dict(manifest, id_files={s: os.path.basename(id_path(root, s)) for s in SPLITS},
                    id_file_sha256=hashes)
    atomic_write_json(os.path.join(root, MANIFEST), manifest)
    return manifest


def load(root: str, dataset_sha256: str | None = None) -> tuple[dict, dict]:
    """Return (manifest, {split: ids array}) after verifying every recorded hash."""
    mpath = os.path.join(root, MANIFEST)
    if not os.path.exists(mpath):
        raise FrozenSplitError(f"no frozen split at {root}; run `freeze` first")
    manifest = read_json(mpath)
    ids = {}
    for s in SPLITS:
        p = id_path(root, s)
        got = sha256(p)
        if got != manifest["id_file_sha256"][s]:
            raise FrozenSplitError(f"{p} sha256 {got} != manifest {manifest['id_file_sha256'][s]}")
        ids[s] = pd.read_csv(p, dtype={"id": "int64"})["id"].to_numpy()
    if dataset_sha256 is not None and dataset_sha256 != manifest["dataset_sha256"]:
        raise FrozenSplitError(f"train.csv sha256 {dataset_sha256} differs from the one the "
                               f"split was frozen on ({manifest['dataset_sha256']})")
    return manifest, ids
