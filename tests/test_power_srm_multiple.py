import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower

from expkit import (
    benjamini_hochberg,
    holm,
    mde_means,
    sample_size_means,
    sample_size_proportions,
    srm_check,
)


def test_sample_size_means_matches_statsmodels():
    n_c, n_t = sample_size_means(sd=2.0, mde=0.1)
    ref = NormalIndPower().solve_power(effect_size=0.05, alpha=0.05, power=0.8, ratio=1)
    assert n_c == pytest.approx(ref, abs=1)
    assert n_t == n_c


def test_unequal_split_needs_more_control():
    n_c, n_t = sample_size_means(sd=1, mde=0.1, ratio=85 / 15)
    assert n_t > n_c
    balanced = sum(sample_size_means(sd=1, mde=0.1))
    assert n_c + n_t > balanced


def test_mde_inverts_sample_size():
    n_c, n_t = sample_size_means(sd=1.5, mde=0.2)
    assert mde_means(1.5, n_c, n_t) == pytest.approx(0.2, rel=0.01)


def test_sample_size_proportions_reasonable():
    # 5% baseline, +10% relative lift: textbook answer is about 31k per arm
    n_c, _ = sample_size_proportions(0.05, 0.10)
    assert 30_000 < n_c < 32_500


def test_srm_detects_mismatch():
    assert not srm_check([50_100, 49_900], [1, 1]).mismatch
    assert srm_check([51_000, 49_000], [1, 1]).mismatch
    assert not srm_check([850_200, 149_800], [0.85, 0.15]).mismatch


@pytest.mark.parametrize("seed", range(5))
def test_corrections_match_statsmodels(seed):
    p = np.random.default_rng(seed).uniform(0, 0.2, 12)
    assert np.allclose(holm(p), multipletests(p, method="holm")[1])
    assert np.allclose(benjamini_hochberg(p), multipletests(p, method="fdr_bh")[1])
