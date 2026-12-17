import numpy as np

from expkit import always_valid_pvalues, cumulative_looks


def test_pvalues_are_monotone_and_bounded():
    rng = np.random.default_rng(0)
    _, _, d, v = cumulative_looks(rng.normal(0, 1, 5000), rng.normal(0.1, 1, 5000), looks=20)
    p = always_valid_pvalues(d, v, tau=0.1)
    assert np.all(np.diff(p) <= 0)
    assert np.all((p > 0) & (p <= 1))


def test_msprt_controls_type_one_error_under_peeking():
    rng = np.random.default_rng(1)
    sims, rejections_msprt, rejections_naive = 400, 0, 0
    from scipy import stats

    for _ in range(sims):
        c, t = rng.normal(0, 1, 4000), rng.normal(0, 1, 4000)
        _, _, d, v = cumulative_looks(c, t, looks=20)
        rejections_msprt += always_valid_pvalues(d, v, tau=0.05)[-1] < 0.05
        naive = 2 * stats.norm.sf(np.abs(d) / np.sqrt(v))
        rejections_naive += (naive < 0.05).any()
    assert rejections_msprt / sims <= 0.07
    assert rejections_naive / sims > 0.12  # peeking at fixed-horizon p-values inflates errors


def test_msprt_detects_real_effect():
    rng = np.random.default_rng(2)
    _, _, d, v = cumulative_looks(rng.normal(0, 1, 20000), rng.normal(0.1, 1, 20000))
    assert always_valid_pvalues(d, v, tau=0.1)[-1] < 0.01
