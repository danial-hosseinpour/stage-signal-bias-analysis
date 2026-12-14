"""Seeded context sampling, shared by all checkpoints.

One master seed produces one index matrix per CEAT test, and every checkpoint uses that same
matrix. A difference between two checkpoints' CES therefore comes from the weights, not from
having sampled different sentences.
"""
from __future__ import annotations

import numpy as np


def sample_indices(master_seed: int, test: int, n_samples: int, n_words: int,
                   n_contexts: int) -> np.ndarray:
    """Context indices for one CEAT test: shape (n_samples, n_words), values in [0, n_contexts).

    Derived from (master_seed, test) via SeedSequence, so tests are independent of one another
    and of the order in which they run.

    One context per stimulus per sample, uniform, independent across stimuli, with replacement
    across samples, as in the original implementation.
    """
    seq = np.random.SeedSequence(entropy=master_seed, spawn_key=(int(test),))
    rng = np.random.default_rng(seq)
    return rng.integers(0, n_contexts, size=(n_samples, n_words), dtype=np.int64)


def gather(vectors_by_stimulus: dict, words: list[str], idx: np.ndarray) -> np.ndarray:
    """Assemble (n_samples, n_words, hidden) from per-stimulus caches and an index matrix."""
    cols = [vectors_by_stimulus[w][idx[:, j]] for j, w in enumerate(words)]
    return np.stack(cols, axis=1)
