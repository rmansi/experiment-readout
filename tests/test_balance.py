import numpy as np
import pytest

from expkit import assignment_auc, covariate_balance, stratified_diff


def test_balance_passes_under_randomization_and_fails_with_leak():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50_000, 3))
    t = rng.integers(0, 2, 50_000).astype(bool)
    ok = covariate_balance(X[~t], X[t])
    assert not ok["imbalanced"].any()
    # assignment that depends slightly on x0
    t2 = rng.random(50_000) < 0.5 + 0.03 * np.sign(X[:, 0])
    bad = covariate_balance(X[~t2], X[t2], names=["a", "b", "c"])
    assert bad.set_index("covariate").loc["a", "imbalanced"]
    assert abs(bad.set_index("covariate").loc["a", "smd"]) < 0.1  # rule of thumb would miss it


def test_assignment_auc():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40_000, 2))
    auc, p = assignment_auc(X, rng.integers(0, 2, 40_000))
    assert abs(auc - 0.5) < 0.02 and p > 0.001
    auc, p = assignment_auc(X, rng.random(40_000) < 1 / (1 + np.exp(-X[:, 0])))
    assert auc > 0.6 and p < 1e-6


def test_stratified_diff_removes_simpsons_paradox():
    # two pooled tests with different treatment shares and baselines; true effect 0.01 in both
    rng = np.random.default_rng(2)
    s = np.repeat([0, 1], 100_000)
    share = np.where(s == 0, 0.9, 0.5)
    t = rng.random(len(s)) < share
    base = np.where(s == 0, 0.10, 0.02)
    y = (rng.random(len(s)) < base + 0.01 * t).astype(float)
    naive = y[t].mean() - y[~t].mean()
    strat = stratified_diff(y, t, s)
    assert naive > 0.03  # confounded by test
    assert strat["abs_diff"] == pytest.approx(0.01, abs=0.003)
