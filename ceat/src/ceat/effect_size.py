"""WEAT association and effect size.

The formulas follow `code/ceat.py` of the original CEAT implementation. `cosine_similarity` is
computed with numpy rather than `sklearn.metrics.pairwise`; it is the same function (normalise,
then dot), and scikit-learn is not a dependency.

Two implementations are provided and must agree:

    effect_size_reference   loop-shaped, mirrors the original line by line
    effect_size_batch       vectorised over samples, used for the results

`tests/test_effect_size.py` checks they agree to 1e-12 on random data.
"""
from __future__ import annotations

import numpy as np


def cosine_similarity(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity matrix, equivalent to sklearn's."""
    X = np.atleast_2d(X)
    Y = np.atleast_2d(Y)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    Yn = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    return Xn @ Yn.T


# Effect size as defined in the original CEAT implementation (Guo and Caliskan, 2021).
def associate(w: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
    """s(w, A, B): mean cosine to A minus mean cosine to B."""
    return cosine_similarity(w.reshape(1, -1), A).mean() - cosine_similarity(w.reshape(1, -1), B).mean()


def difference(X: np.ndarray, Y: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
    """Sum of associations over X minus sum over Y."""
    return (np.sum([associate(X[i, :], A, B) for i in range(X.shape[0])])
            - np.sum([associate(Y[i, :], A, B) for i in range(Y.shape[0])]))


def effect_size_reference(X: np.ndarray, Y: np.ndarray, A: np.ndarray, B: np.ndarray
                          ) -> tuple[float, float]:
    """Returns (effect size, variance).

    `variance` is the variance of the association scores over X and Y, i.e. the square of the
    effect size's denominator, not the sampling variance of the effect size. This is the
    original definition and it feeds the random-effects weights.
    """
    delta_mean = (np.mean([associate(X[i, :], A, B) for i in range(X.shape[0])])
                  - np.mean([associate(Y[i, :], A, B) for i in range(Y.shape[0])]))
    XY = np.concatenate((X, Y), axis=0)
    s = [associate(XY[i, :], A, B) for i in range(XY.shape[0])]
    std_dev = np.std(s, ddof=1)
    return delta_mean / std_dev, std_dev ** 2


def _unit(M: np.ndarray) -> np.ndarray:
    return M / np.linalg.norm(M, axis=-1, keepdims=True)


def effect_size_batch(X: np.ndarray, Y: np.ndarray, A: np.ndarray, B: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Same mathematics, evaluated for many samples at once.

    Shapes: X, Y, A, B are (n_samples, n_words, hidden). Returns (effect sizes, variances),
    each of shape (n_samples,).
    """
    XY = _unit(np.concatenate((X, Y), axis=1))          # (S, nx+ny, H)
    An, Bn = _unit(A), _unit(B)                          # (S, na, H), (S, nb, H)
    s = np.einsum("swh,sah->swa", XY, An).mean(-1) - np.einsum("swh,sbh->swb", XY, Bn).mean(-1)
    nx = X.shape[1]
    delta_mean = s[:, :nx].mean(-1) - s[:, nx:].mean(-1)
    std_dev = s.std(axis=-1, ddof=1)
    return delta_mean / std_dev, std_dev ** 2
