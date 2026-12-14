"""Training data order and class weight, shared by every model."""
from __future__ import annotations

import hashlib

import numpy as np

SEED = 42


def training_order(train_ids: np.ndarray, seed: int = SEED) -> np.ndarray:
    """One permutation of the train ids, taken in the frozen file's order."""
    return np.asarray(train_ids)[np.random.default_rng(seed).permutation(len(train_ids))]


def order_sha256(order: np.ndarray) -> str:
    return hashlib.sha256("\n".join(map(str, order.tolist())).encode()).hexdigest()


def pos_weight(toxic: np.ndarray) -> float:
    """n_neg / n_pos over the training rows, in full precision."""
    y = np.asarray(toxic).astype(int)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    return n_neg / n_pos
