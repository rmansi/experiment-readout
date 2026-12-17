"""Sample ratio mismatch (SRM) check.

If the observed split differs from the designed split by more than chance,
the assignment or logging is broken and the effect estimates can't be
trusted. A strict threshold (p < 0.001) is the usual convention because the
test is run on every experiment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class SRMResult:
    observed: list[int]
    expected: list[float]
    chi2: float
    p_value: float
    threshold: float

    @property
    def mismatch(self) -> bool:
        return self.p_value < self.threshold


def srm_check(observed, expected_ratios, threshold: float = 0.001) -> SRMResult:
    obs = np.asarray(observed, dtype=float)
    ratios = np.asarray(expected_ratios, dtype=float)
    if obs.shape != ratios.shape:
        raise ValueError("observed and expected_ratios must have the same length")
    expected = obs.sum() * ratios / ratios.sum()
    chi2, p = stats.chisquare(obs, expected)
    return SRMResult(
        observed=[int(o) for o in obs],
        expected=[float(e) for e in expected],
        chi2=float(chi2),
        p_value=float(p),
        threshold=threshold,
    )
