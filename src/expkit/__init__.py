"""expkit: statistics for reading out online experiments."""

from .balance import assignment_auc, covariate_balance, stratified_diff
from .multiple import benjamini_hochberg, holm
from .power import mde_means, mde_proportions, sample_size_means, sample_size_proportions
from .readout import ExperimentConfig, Readout, run_readout, to_markdown
from .segments import segment_effects
from .sequential import always_valid_pvalues, cumulative_looks, msprt_lambda
from .srm import srm_check
from .stats import TestResult, bootstrap_diff, proportion_ztest, ratio_metric_delta, welch_ttest
from .variance_reduction import cupac, cuped, regression_adjusted

__all__ = [
    "ExperimentConfig",
    "Readout",
    "TestResult",
    "always_valid_pvalues",
    "assignment_auc",
    "covariate_balance",
    "stratified_diff",
    "benjamini_hochberg",
    "bootstrap_diff",
    "cumulative_looks",
    "cupac",
    "cuped",
    "holm",
    "mde_means",
    "mde_proportions",
    "msprt_lambda",
    "proportion_ztest",
    "ratio_metric_delta",
    "regression_adjusted",
    "run_readout",
    "sample_size_means",
    "sample_size_proportions",
    "segment_effects",
    "srm_check",
    "to_markdown",
    "welch_ttest",
]

__version__ = "0.1.0"
