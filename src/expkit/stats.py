"""Two-sample tests for experiment metrics.

Every function returns a :class:`TestResult` so results from different
methods (Welch, z-test, delta method, CUPED, regression adjustment,
bootstrap) can be put in one table and compared.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


@dataclass
class TestResult:
    method: str
    n_control: int
    n_treatment: int
    control_mean: float
    treatment_mean: float
    abs_diff: float
    abs_ci_low: float
    abs_ci_high: float
    rel_diff: float
    rel_ci_low: float
    rel_ci_high: float
    std_error: float
    p_value: float
    alpha: float = 0.05

    @property
    def significant(self) -> bool:
        return self.p_value < self.alpha

    def to_dict(self) -> dict:
        d = asdict(self)
        d["significant"] = self.significant
        return d


def _z(alpha: float) -> float:
    return float(stats.norm.ppf(1 - alpha / 2))


def _relative_ci(
    mean_c: float, mean_t: float, var_mean_c: float, var_mean_t: float, alpha: float
) -> tuple[float, float, float]:
    """Relative lift (mean_t / mean_c - 1) with a delta-method CI.

    var_mean_* are the variances of the sample means, i.e. s^2 / n.
    """
    if mean_c == 0:
        return float("nan"), float("nan"), float("nan")
    ratio = mean_t / mean_c
    var_ratio = var_mean_t / mean_c**2 + mean_t**2 * var_mean_c / mean_c**4
    half = _z(alpha) * np.sqrt(var_ratio)
    return ratio - 1, ratio - 1 - half, ratio - 1 + half


def _from_moments(
    method: str,
    n_c: int,
    n_t: int,
    mean_c: float,
    mean_t: float,
    var_mean_c: float,
    var_mean_t: float,
    alpha: float,
    p_value: float | None = None,
    diff: float | None = None,
) -> TestResult:
    diff = mean_t - mean_c if diff is None else diff
    se = float(np.sqrt(var_mean_c + var_mean_t))
    if p_value is None:
        p_value = 2 * stats.norm.sf(abs(diff) / se) if se > 0 else float("nan")
    half = _z(alpha) * se
    rel, rel_lo, rel_hi = _relative_ci(mean_c, mean_t, var_mean_c, var_mean_t, alpha)
    return TestResult(
        method=method,
        n_control=int(n_c),
        n_treatment=int(n_t),
        control_mean=float(mean_c),
        treatment_mean=float(mean_t),
        abs_diff=float(diff),
        abs_ci_low=float(diff - half),
        abs_ci_high=float(diff + half),
        rel_diff=float(rel),
        rel_ci_low=float(rel_lo),
        rel_ci_high=float(rel_hi),
        std_error=se,
        p_value=float(p_value),
        alpha=alpha,
    )


def welch_ttest(control, treatment, alpha: float = 0.05) -> TestResult:
    """Welch's t-test for a difference in means (unequal variances)."""
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    n_c, n_t = len(c), len(t)
    vc, vt = c.var(ddof=1) / n_c, t.var(ddof=1) / n_t
    se = np.sqrt(vc + vt)
    diff = t.mean() - c.mean()
    # Welch-Satterthwaite degrees of freedom
    df = (vc + vt) ** 2 / (vc**2 / (n_c - 1) + vt**2 / (n_t - 1))
    p = 2 * stats.t.sf(abs(diff) / se, df) if se > 0 else float("nan")
    return _from_moments("welch_t", n_c, n_t, c.mean(), t.mean(), vc, vt, alpha, p)


def proportion_ztest(successes_c: int, n_c: int, successes_t: int, n_t: int, alpha: float = 0.05) -> TestResult:
    """Two-proportion z-test. Pooled SE for the p-value, unpooled SE for the CI."""
    p_c, p_t = successes_c / n_c, successes_t / n_t
    pooled = (successes_c + successes_t) / (n_c + n_t)
    se_pooled = np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    p_value = 2 * stats.norm.sf(abs(p_t - p_c) / se_pooled) if se_pooled > 0 else float("nan")
    vc, vt = p_c * (1 - p_c) / n_c, p_t * (1 - p_t) / n_t
    return _from_moments("two_prop_z", n_c, n_t, p_c, p_t, vc, vt, alpha, p_value)


def ratio_metric_delta(num_c, den_c, num_t, den_t, alpha: float = 0.05) -> TestResult:
    """Ratio metric (sum(num) / sum(den)) with delta-method variance.

    Use this when the analysis unit (e.g. a visit) is not the randomization
    unit (e.g. a user): treating visits as independent understates the
    variance. Inputs are per-randomization-unit totals.
    """

    def moments(num, den):
        num = np.asarray(num, dtype=float)
        den = np.asarray(den, dtype=float)
        n = len(num)
        mx, my = num.mean(), den.mean()
        if my == 0:
            raise ValueError("denominator sums to zero")
        cov = np.cov(num, den, ddof=1)
        r = mx / my
        var_r = (cov[0, 0] - 2 * r * cov[0, 1] + r**2 * cov[1, 1]) / (n * my**2)
        return n, r, var_r

    n_c, r_c, v_c = moments(num_c, den_c)
    n_t, r_t, v_t = moments(num_t, den_t)
    return _from_moments("delta_ratio", n_c, n_t, r_c, r_t, v_c, v_t, alpha)


def bootstrap_diff(
    control,
    treatment,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int | None = 0,
) -> TestResult:
    """Percentile bootstrap CI for the difference in means.

    Useful as a check on the normal approximation for heavy-tailed metrics
    such as revenue. The p-value is the two-sided bootstrap p-value from
    the shifted (null) distribution.
    """
    rng = np.random.default_rng(seed)
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    n_c, n_t = len(c), len(t)
    diff = t.mean() - c.mean()
    boot_c = np.empty(n_boot)
    boot_t = np.empty(n_boot)
    for i in range(n_boot):
        boot_c[i] = c[rng.integers(0, n_c, n_c)].mean()
        boot_t[i] = t[rng.integers(0, n_t, n_t)].mean()
    diffs = boot_t - boot_c
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    centered = diffs - diffs.mean()
    p = float(np.mean(np.abs(centered) >= abs(diff)))
    p = max(p, 1 / n_boot)
    rel = boot_t / boot_c - 1
    rel_lo, rel_hi = np.quantile(rel, [alpha / 2, 1 - alpha / 2])
    return TestResult(
        method="bootstrap",
        n_control=n_c,
        n_treatment=n_t,
        control_mean=float(c.mean()),
        treatment_mean=float(t.mean()),
        abs_diff=float(diff),
        abs_ci_low=float(lo),
        abs_ci_high=float(hi),
        rel_diff=float(t.mean() / c.mean() - 1) if c.mean() else float("nan"),
        rel_ci_low=float(rel_lo),
        rel_ci_high=float(rel_hi),
        std_error=float(diffs.std(ddof=1)),
        p_value=p,
        alpha=alpha,
    )
