import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

from expkit import bootstrap_diff, proportion_ztest, ratio_metric_delta, welch_ttest


def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    c, t = rng.normal(10, 3, 500), rng.normal(10.4, 4, 700)
    r = welch_ttest(c, t)
    ref = stats.ttest_ind(t, c, equal_var=False)
    assert r.p_value == pytest.approx(ref.pvalue, rel=1e-9)
    assert r.abs_diff == pytest.approx(t.mean() - c.mean())
    assert r.abs_ci_low < r.abs_diff < r.abs_ci_high


def test_proportion_z_matches_statsmodels():
    r = proportion_ztest(120, 2000, 160, 2000)
    _, p = proportions_ztest([160, 120], [2000, 2000])
    assert r.p_value == pytest.approx(p, rel=1e-9)
    assert r.rel_diff == pytest.approx(160 / 120 - 1)


def test_delta_method_matches_bootstrap_variance():
    rng = np.random.default_rng(2)
    n = 4000
    sessions_c = rng.poisson(3, n) + 1
    sessions_t = rng.poisson(3, n) + 1
    clicks_c = rng.binomial(sessions_c, 0.20)
    clicks_t = rng.binomial(sessions_t, 0.22)
    r = ratio_metric_delta(clicks_c, sessions_c, clicks_t, sessions_t)
    # bootstrap SE of the ratio difference at the user level
    boots = []
    for _ in range(400):
        i = rng.integers(0, n, n)
        j = rng.integers(0, n, n)
        boots.append(clicks_t[j].sum() / sessions_t[j].sum() - clicks_c[i].sum() / sessions_c[i].sum())
    assert r.std_error == pytest.approx(np.std(boots, ddof=1), rel=0.15)


def test_bootstrap_agrees_with_welch_on_normal_data():
    rng = np.random.default_rng(3)
    c, t = rng.normal(0, 1, 2000), rng.normal(0.1, 1, 2000)
    b = bootstrap_diff(c, t, n_boot=1000)
    w = welch_ttest(c, t)
    assert b.abs_ci_low == pytest.approx(w.abs_ci_low, abs=0.02)
    assert b.abs_ci_high == pytest.approx(w.abs_ci_high, abs=0.02)
