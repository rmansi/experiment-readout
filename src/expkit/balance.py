"""Randomization checks beyond the sample ratio.

* :func:`covariate_balance` - per-covariate standardized mean difference and
  a Welch test with Bonferroni correction. At millions of users the common
  "|SMD| < 0.1" rule of thumb is far too loose: a real randomization gives
  SMDs on the order of sqrt(1/n_c + 1/n_t), so the test is the better guide.
* :func:`assignment_auc` - can a model predict assignment from pre-treatment
  features? Under randomization the cross-fitted AUC is 0.5.
* :func:`stratified_diff` - post-stratified difference in means, weighting
  each stratum's effect by its share of units.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def covariate_balance(X_c, X_t, names=None, alpha: float = 0.001) -> pd.DataFrame:
    X_c = np.asarray(X_c, dtype=float)
    X_t = np.asarray(X_t, dtype=float)
    if X_c.ndim == 1:
        X_c, X_t = X_c[:, None], X_t[:, None]
    k = X_c.shape[1]
    names = list(names) if names is not None else [f"x{i}" for i in range(k)]
    rows = []
    for j in range(k):
        a, b = X_c[:, j], X_t[:, j]
        pooled_sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        smd = (b.mean() - a.mean()) / pooled_sd if pooled_sd > 0 else 0.0
        p = stats.ttest_ind(b, a, equal_var=False).pvalue
        rows.append({"covariate": names[j], "smd": smd, "p_value": p})
    out = pd.DataFrame(rows)
    out["p_bonferroni"] = np.minimum(1.0, out["p_value"] * k)
    out["imbalanced"] = out["p_bonferroni"] < alpha
    # SMD you'd expect from chance alone (1 SE of the SMD)
    out["chance_smd_scale"] = np.sqrt(1 / len(X_c) + 1 / len(X_t))
    return out


def assignment_auc(X, treatment, fit_rows: int | None = 1_000_000, seed: int = 0) -> tuple[float, float]:
    """Cross-fitted AUC of a classifier predicting assignment from X.

    Returns (auc, p_value) where the p-value is from the Mann-Whitney
    normal approximation against AUC = 0.5 on the held-out fold.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    X = np.asarray(X)
    t = np.asarray(treatment).astype(bool)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(t))
    half = len(t) // 2
    train, test = idx[:half], idx[half:]
    if fit_rows is not None and len(train) > fit_rows:
        train = train[:fit_rows]
    m = HistGradientBoostingClassifier(max_iter=150, random_state=seed).fit(X[train], t[train])
    auc = float(roc_auc_score(t[test], m.predict_proba(X[test])[:, 1]))
    n1, n0 = int(t[test].sum()), int((~t[test]).sum())
    se = np.sqrt((n1 + n0 + 1) / (12 * n1 * n0))
    return auc, float(2 * stats.norm.sf(abs(auc - 0.5) / se))


def stratified_diff(y, treatment, strata, alpha: float = 0.05) -> dict:
    """Post-stratified difference in means with its standard error."""
    df = pd.DataFrame({"y": np.asarray(y, dtype=float), "t": np.asarray(treatment).astype(bool), "s": strata})
    n = len(df)
    est = var = 0.0
    for _, g in df.groupby("s", observed=True):
        c, t = g.y[~g.t], g.y[g.t]
        if len(c) < 2 or len(t) < 2:
            continue
        w = len(g) / n
        est += w * (t.mean() - c.mean())
        var += w**2 * (c.var(ddof=1) / len(c) + t.var(ddof=1) / len(t))
    se = float(np.sqrt(var))
    z = stats.norm.ppf(1 - alpha / 2)
    return {
        "abs_diff": float(est),
        "ci_low": float(est - z * se),
        "ci_high": float(est + z * se),
        "std_error": se,
        "p_value": float(2 * stats.norm.sf(abs(est) / se)) if se > 0 else float("nan"),
    }
