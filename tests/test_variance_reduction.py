import numpy as np
import pytest

from expkit import cuped, regression_adjusted, welch_ttest


def _data(rng, n=20_000, effect=0.05, rho=0.7):
    x = rng.normal(0, 1, n)
    y = rho * x + np.sqrt(1 - rho**2) * rng.normal(0, 1, n)
    t = rng.integers(0, 2, n)
    y = y + effect * t
    return x, y, t


def test_cuped_reduces_variance_by_rho_squared():
    rng = np.random.default_rng(0)
    x, y, t = _data(rng)
    r = cuped(y[t == 0], x[t == 0], y[t == 1], x[t == 1])
    assert r.variance_reduction == pytest.approx(0.49, abs=0.03)
    raw = welch_ttest(y[t == 0], y[t == 1])
    assert r.result.std_error < raw.std_error


def test_regression_adjusted_matches_cuped_with_one_covariate():
    rng = np.random.default_rng(1)
    x, y, t = _data(rng)
    c = cuped(y[t == 0], x[t == 0], y[t == 1], x[t == 1]).result
    r = regression_adjusted(y, t, x).result
    assert r.abs_diff == pytest.approx(c.abs_diff, abs=0.005)
    assert r.std_error == pytest.approx(c.std_error, rel=0.03)


def test_adjustment_is_unbiased():
    rng = np.random.default_rng(2)
    est = []
    for _ in range(200):
        x, y, t = _data(rng, n=2000, effect=0.1)
        est.append(cuped(y[t == 0], x[t == 0], y[t == 1], x[t == 1]).result.abs_diff)
    assert np.mean(est) == pytest.approx(0.1, abs=0.01)


def test_cupac_learns_nonlinear_covariate_and_stays_unbiased():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(5)
    n = 40_000
    X = rng.normal(size=(n, 3))
    signal = np.sin(2 * X[:, 0]) + X[:, 1] ** 2
    t = rng.integers(0, 2, n)
    y = signal + rng.normal(0, 0.5, n) + 0.05 * t
    from expkit import cupac

    r = cupac(y, t, X, fit_rows=None)
    assert r.variance_reduction > 0.7
    assert r.result.abs_diff == pytest.approx(0.05, abs=0.02)
