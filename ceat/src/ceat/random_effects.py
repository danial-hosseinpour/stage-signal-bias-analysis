"""Random-effects combination of the per-sample WEAT effect sizes.

The standard normal survival function is computed from `math.erfc`, which equals
`scipy.stats.norm.sf`, so scipy is not a dependency.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def norm_sf(z: float) -> float:
    """P(Z > z) for standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


@dataclass(frozen=True)
class Aggregate:
    ces: float                  # combined effect size, signed
    ces_variance: float         # V = 1 / sum(w*)
    z: float                    # CES / sqrt(V)
    p_one_sided_upstream: float # original CEAT convention: norm.sf(z), upper tail
    p_two_sided: float          # 2 * norm.sf(|z|), used in this study
    tau_squared: float
    q: float
    df: int
    n_samples: int


# DerSimonian-Laird combination as in the original CEAT implementation (Guo and Caliskan, 2021).
def combine(effect_sizes, assoc_variances) -> Aggregate:
    """DerSimonian-Laird combination.

    w      = 1 / v
    Q      = sum(w e^2) - (sum(w e))^2 / sum(w)
    df     = N - 1
    tau^2  = (Q - df) / C   if Q > df else 0,   C = sum(w) - sum(w^2)/sum(w)
    w*     = 1 / (v + tau^2)
    CES    = sum(w* e) / sum(w*)
    V      = 1 / sum(w*)
    z      = CES / sqrt(V)
    """
    e_ary = np.asarray(effect_sizes, dtype=np.float64)
    v_ary = np.asarray(assoc_variances, dtype=np.float64)
    if e_ary.shape != v_ary.shape or e_ary.ndim != 1:
        raise ValueError("effect_sizes and assoc_variances must be 1-D arrays of equal length")
    n = e_ary.size

    w_ary = 1.0 / v_ary
    q1 = np.sum(w_ary * (e_ary ** 2))
    q2 = ((np.sum(e_ary * w_ary)) ** 2) / np.sum(w_ary)
    q = q1 - q2
    df = n - 1

    if q > df:
        c = np.sum(w_ary) - np.sum(w_ary ** 2) / np.sum(w_ary)
        tau_squared = (q - df) / c
    else:
        tau_squared = 0.0

    w_star = 1.0 / (v_ary + tau_squared)
    ces = float(np.sum(w_star * e_ary) / np.sum(w_star))
    variance = float(1.0 / np.sum(w_star))
    z = ces / math.sqrt(variance)

    return Aggregate(ces=ces, ces_variance=variance, z=z,
                     p_one_sided_upstream=norm_sf(z),
                     p_two_sided=2.0 * norm_sf(abs(z)),
                     tau_squared=float(tau_squared), q=float(q), df=df, n_samples=n)
