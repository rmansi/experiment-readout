"""Sample size and minimum detectable effect (MDE) for two-arm tests.

``ratio`` is n_treatment / n_control, so unequal splits (e.g. 85/15) are
handled directly.
"""

from __future__ import annotations

import math

from scipy import stats


def _zs(alpha: float, power: float, two_sided: bool) -> float:
    z_a = stats.norm.ppf(1 - alpha / 2) if two_sided else stats.norm.ppf(1 - alpha)
    return float(z_a + stats.norm.ppf(power))


def sample_size_means(
    sd: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
) -> tuple[int, int]:
    """(n_control, n_treatment) to detect an absolute difference ``mde``."""
    if mde <= 0 or sd <= 0:
        raise ValueError("mde and sd must be positive")
    n_c = _zs(alpha, power, two_sided) ** 2 * sd**2 * (1 + 1 / ratio) / mde**2
    return math.ceil(n_c), math.ceil(n_c * ratio)


def sample_size_proportions(
    p_control: float,
    mde: float,
    relative: bool = True,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
) -> tuple[int, int]:
    """(n_control, n_treatment) to detect a change in a conversion rate.

    ``mde`` is relative (0.05 = +5%) by default, absolute if ``relative=False``.
    Uses the unpooled variance under the alternative.
    """
    p_t = p_control * (1 + mde) if relative else p_control + mde
    if not 0 < p_control < 1 or not 0 < p_t < 1:
        raise ValueError("rates must be in (0, 1)")
    delta = abs(p_t - p_control)
    var = p_control * (1 - p_control) + p_t * (1 - p_t) / ratio
    n_c = _zs(alpha, power, two_sided) ** 2 * var / delta**2
    return math.ceil(n_c), math.ceil(n_c * ratio)


def mde_means(
    sd: float,
    n_control: int,
    n_treatment: int,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> float:
    """Smallest absolute difference in means detectable with given sizes."""
    return _zs(alpha, power, two_sided) * sd * math.sqrt(1 / n_control + 1 / n_treatment)


def mde_proportions(
    p_control: float,
    n_control: int,
    n_treatment: int,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> float:
    """Smallest absolute change in a rate detectable (baseline variance)."""
    sd = math.sqrt(p_control * (1 - p_control))
    return mde_means(sd, n_control, n_treatment, alpha, power, two_sided)
