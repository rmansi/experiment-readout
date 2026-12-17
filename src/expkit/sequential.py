"""Always-valid inference for continuous monitoring (mSPRT).

Checking a fixed-horizon p-value every day and stopping at the first
p < 0.05 inflates the false positive rate well above 5%. The mixture
sequential probability ratio test (Johari et al., 2017, "Peeking at A/B
tests") gives p-values that stay valid however often you look.

For a difference in means with estimate d_n and variance V_n, and a
N(0, tau^2) mixing distribution over the true effect:

    Lambda_n = sqrt(V_n / (V_n + tau^2)) * exp(tau^2 d_n^2 / (2 V_n (V_n + tau^2)))
    p_n      = min(p_{n-1}, 1 / Lambda_n)
"""

from __future__ import annotations

import numpy as np


def msprt_lambda(diff, var, tau: float) -> np.ndarray:
    diff = np.asarray(diff, dtype=float)
    var = np.asarray(var, dtype=float)
    tau2 = tau**2
    log_lam = 0.5 * np.log(var / (var + tau2)) + tau2 * diff**2 / (2 * var * (var + tau2))
    return np.exp(np.minimum(log_lam, 700))


def always_valid_pvalues(diff, var, tau: float) -> np.ndarray:
    """Running always-valid p-values for a sequence of looks."""
    lam = msprt_lambda(diff, var, tau)
    return np.minimum.accumulate(np.minimum(1.0, 1.0 / lam))


def cumulative_looks(y_c, y_t, looks: int = 20, fractions=None):
    """Difference in means and its variance at interim looks.

    Looks are ``looks`` evenly spaced points, or the given ``fractions`` of
    the data (e.g. ``np.geomspace(0.001, 1, 40)`` for frequent early looks).
    Units are assumed to arrive in the order given.
    """
    y_c = np.asarray(y_c, dtype=float)
    y_t = np.asarray(y_t, dtype=float)
    if fractions is None:
        fractions = np.linspace(1 / looks, 1, looks)
    out = []
    for f in fractions:
        c = y_c[: max(2, int(len(y_c) * f))]
        t = y_t[: max(2, int(len(y_t) * f))]
        out.append((len(c), len(t), t.mean() - c.mean(), c.var(ddof=1) / len(c) + t.var(ddof=1) / len(t)))
    arr = np.array(out)
    return arr[:, 0].astype(int), arr[:, 1].astype(int), arr[:, 2], arr[:, 3]
