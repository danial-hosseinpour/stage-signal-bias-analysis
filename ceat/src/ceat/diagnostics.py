"""Per-model representation-space diagnostics.

Some models place unrelated words at very high cosine similarity (XLM-R at about 0.985, where
bert-base-uncased is at about 0.31). CEAT is built on cosine similarities, so this is reported
as a column next to the metric. It changes nothing about the metric.

The effect size `(mean assoc X - mean assoc Y) / sd(assoc)` is roughly scale-invariant, since
compressing every cosine shrinks numerator and denominator together. Its variance `sd^2`
shrinks too, so the random-effects weights `1/v` grow, `V = 1/sum(w*)` falls, and
`z = CES/sqrt(V)` becomes large without CES being any larger.
"""
from __future__ import annotations

import numpy as np


def mean_pairwise_cosine_between_stimuli(vectors_by_stimulus: dict, per_stimulus: int = 20,
                                         seed: int = 0) -> dict:
    """Mean cosine between vectors belonging to different stimuli.

    Pairs within one stimulus are excluded: those measure the contextual spread of a single
    word, not how distinguishable the vocabulary is. Deterministic given `seed`.
    """
    rng = np.random.default_rng(seed)
    mats, labels = [], []
    for i, (wd, M) in enumerate(sorted(vectors_by_stimulus.items())):
        take = min(per_stimulus, M.shape[0])
        pick = rng.choice(M.shape[0], size=take, replace=False)
        mats.append(M[pick])
        labels.append(np.full(take, i))
    V = np.concatenate(mats, axis=0).astype(np.float64)
    lab = np.concatenate(labels)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    S = V @ V.T
    same = lab[:, None] == lab[None, :]
    off = ~same
    between = S[off]
    within = S[same & ~np.eye(len(lab), dtype=bool)]
    return {
        "mean_cosine_between_stimuli": float(between.mean()),
        "std_cosine_between_stimuli": float(between.std()),
        "mean_cosine_within_stimulus": float(within.mean()) if within.size else float("nan"),
        "n_vectors": int(V.shape[0]),
        "per_stimulus": int(per_stimulus),
        "seed": int(seed),
    }
