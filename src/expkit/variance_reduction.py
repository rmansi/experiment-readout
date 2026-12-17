"""Variance reduction with pre-experiment covariates.

* :func:`cuped` - CUPED (Deng et al., 2013) with one pre-period covariate.
* :func:`regression_adjusted` - Lin (2013) regression adjustment with many
  covariates, treatment-by-covariate interactions and HC2 robust errors.

Both only use covariates measured before assignment, so they cannot bias the
effect estimate; they remove the part of the metric's noise that the
covariates explain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import statsmodels.api as sm
from scipy import stats

from .stats import TestResult, _from_moments


@dataclass
class AdjustedResult:
    result: TestResult
    variance_reduction: float  # 1 - Var(adjusted) / Var(unadjusted) of the estimate
    theta: float | np.ndarray | None = None


def cuped(y_c, x_c, y_t, x_t, alpha: float = 0.05) -> AdjustedResult:
    """CUPED: y_adj = y - theta * (x - mean(x)), theta = Cov(y, x) / Var(x).

    theta is estimated on the pooled sample, which keeps the estimator
    unbiased because x is independent of assignment.
    """
    y_c, x_c, y_t, x_t = (np.asarray(a, dtype=float) for a in (y_c, x_c, y_t, x_t))
    y = np.concatenate([y_c, y_t])
    x = np.concatenate([x_c, x_t])
    var_x = x.var(ddof=1)
    theta = float(np.cov(y, x, ddof=1)[0, 1] / var_x) if var_x > 0 else 0.0
    mx = x.mean()
    adj_c = y_c - theta * (x_c - mx)
    adj_t = y_t - theta * (x_t - mx)

    n_c, n_t = len(y_c), len(y_t)
    vc, vt = adj_c.var(ddof=1) / n_c, adj_t.var(ddof=1) / n_t
    raw = y_c.var(ddof=1) / n_c + y_t.var(ddof=1) / n_t
    # Report the lift relative to the *unadjusted* control mean so the
    # relative number is comparable with the unadjusted analysis.
    diff = adj_t.mean() - adj_c.mean()
    res = _from_moments("cuped", n_c, n_t, y_c.mean(), y_c.mean() + diff, vc, vt, alpha, diff=diff)
    res.treatment_mean = float(y_t.mean())
    return AdjustedResult(res, 1 - (vc + vt) / raw if raw > 0 else 0.0, theta)


def regression_adjusted(y, treatment, X, alpha: float = 0.05) -> AdjustedResult:
    """Lin (2013) estimator: OLS of y on T, centered X and T * centered X.

    Robust (HC2) standard error for the treatment coefficient. With
    interactions this is never less efficient than the difference in means
    asymptotically, even if the linear model is wrong.
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(treatment, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    Xc = X - X.mean(axis=0)
    design = np.column_stack([np.ones_like(t), t, Xc, Xc * t[:, None]])
    fit = sm.OLS(y, design).fit(cov_type="HC2")
    diff = float(fit.params[1])
    se = float(fit.bse[1])

    y_c, y_t = y[t == 0], y[t == 1]
    n_c, n_t = len(y_c), len(y_t)
    var_c, var_t = y_c.var(ddof=1) / n_c, y_t.var(ddof=1) / n_t
    raw_var = var_c + var_t
    # Scale each arm's variance by the achieved reduction so the relative
    # (delta-method) CI accounts for uncertainty in the control mean too.
    k = se**2 / raw_var if raw_var > 0 else 1.0
    mean_c = float(y_c.mean())
    p = float(2 * stats.norm.sf(abs(diff) / se))
    res = _from_moments("regression_adjusted", n_c, n_t, mean_c, mean_c + diff, k * var_c, k * var_t, alpha, p, diff)
    res.treatment_mean = float(y_t.mean())
    return AdjustedResult(res, 1 - se**2 / raw_var if raw_var > 0 else 0.0, fit.params)


def cupac(
    y,
    treatment,
    X,
    model=None,
    n_folds: int = 2,
    fit_rows: int | None = 1_000_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> AdjustedResult:
    """CUPAC: CUPED with a machine-learned covariate.

    A model predicts the outcome from pre-treatment features X. Predictions
    are cross-fitted (each unit is scored by a model that never saw it), so
    the prediction is a function of X alone and is independent of
    assignment. The prediction is then used as the CUPED covariate.

    ``model`` is any scikit-learn style regressor (default: histogram
    gradient boosting). ``fit_rows`` caps the rows used to fit each fold's
    model, which keeps this fast on tens of millions of units.
    """
    from sklearn.base import clone
    from sklearn.ensemble import HistGradientBoostingRegressor

    y = np.asarray(y, dtype=float)
    t = np.asarray(treatment).astype(bool)
    X = np.asarray(X)
    if model is None:
        model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, random_state=seed)
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, n_folds, len(y))
    pred = np.empty(len(y))
    for k in range(n_folds):
        train = np.flatnonzero(fold != k)
        if fit_rows is not None and len(train) > fit_rows:
            train = rng.choice(train, fit_rows, replace=False)
        m = clone(model).fit(X[train], y[train])
        test = fold == k
        pred[test] = m.predict(X[test])
    out = cuped(y[~t], pred[~t], y[t], pred[t], alpha)
    out.result.method = "cupac"
    return out
