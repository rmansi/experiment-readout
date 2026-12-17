"""One-call experiment readout: validity checks, metrics, and a decision.

Decision rule (pre-registered in the config, not chosen after the fact):

* ``invalid``  - sample ratio mismatch; don't read the metrics.
* ``ship``     - primary metric improves significantly after Holm correction
                 across treatment arms, and no guardrail is significantly worse.
* ``hold``     - primary metric improves but a guardrail is significantly worse.
* ``no_ship``  - primary metric is significantly worse.
* ``inconclusive`` - none of the above.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .multiple import holm
from .srm import SRMResult, srm_check
from .stats import TestResult, proportion_ztest, welch_ttest
from .variance_reduction import cuped, regression_adjusted


@dataclass
class ExperimentConfig:
    arm_col: str
    control: str
    treatments: list[str]
    primary: str
    secondary: list[str] = field(default_factory=list)
    # guardrail -> direction that is bad: "decrease" or "increase"
    guardrails: dict[str, str] = field(default_factory=dict)
    expected_split: dict[str, float] | None = None
    binary_metrics: list[str] = field(default_factory=list)
    cuped_covariate: str | None = None
    adjust_covariates: list[str] = field(default_factory=list)
    alpha: float = 0.05


@dataclass
class Readout:
    config: ExperimentConfig
    srm: SRMResult
    results: pd.DataFrame
    decisions: dict[str, str]


def _analyze(df, cfg: ExperimentConfig, metric: str, treatment: str) -> list[TestResult]:
    c = df[df[cfg.arm_col] == cfg.control]
    t = df[df[cfg.arm_col] == treatment]
    out = []
    if metric in cfg.binary_metrics:
        out.append(proportion_ztest(int(c[metric].sum()), len(c), int(t[metric].sum()), len(t), cfg.alpha))
    else:
        out.append(welch_ttest(c[metric], t[metric], cfg.alpha))
    if cfg.cuped_covariate:
        out.append(cuped(c[metric], c[cfg.cuped_covariate], t[metric], t[cfg.cuped_covariate], cfg.alpha).result)
    if cfg.adjust_covariates:
        sub = pd.concat([c, t])
        X = pd.get_dummies(sub[cfg.adjust_covariates], drop_first=True, dtype=float).to_numpy()
        tr = (sub[cfg.arm_col] == treatment).to_numpy(dtype=float)
        out.append(regression_adjusted(sub[metric].to_numpy(dtype=float), tr, X, cfg.alpha).result)
    return out


def run_readout(df: pd.DataFrame, cfg: ExperimentConfig) -> Readout:
    arms = [cfg.control, *cfg.treatments]
    counts = [int((df[cfg.arm_col] == a).sum()) for a in arms]
    split = cfg.expected_split or {a: 1.0 for a in arms}
    srm = srm_check(counts, [split[a] for a in arms])

    rows = []
    metrics = [cfg.primary, *cfg.secondary, *cfg.guardrails]
    for treatment in cfg.treatments:
        for metric in dict.fromkeys(metrics):
            role = "primary" if metric == cfg.primary else "guardrail" if metric in cfg.guardrails else "secondary"
            for r in _analyze(df, cfg, metric, treatment):
                d = r.to_dict()
                d.update(treatment=treatment, metric=metric, role=role)
                rows.append(d)
    res = pd.DataFrame(rows)

    # Holm across treatment arms for the primary metric, using the most
    # precise pre-specified estimator (last one computed for the metric).
    primary = res[res["role"] == "primary"].groupby("treatment").tail(1)
    adj = dict(zip(primary["treatment"], holm(primary["p_value"])))
    res["p_holm_primary"] = res["treatment"].map(adj).where(res["role"] == "primary")

    decisions = {}
    for treatment in cfg.treatments:
        if srm.mismatch:
            decisions[treatment] = "invalid"
            continue
        p = primary[primary["treatment"] == treatment].iloc[0]
        sig = adj[treatment] < cfg.alpha
        guard_bad = False
        for g, bad in cfg.guardrails.items():
            gr = res[(res["treatment"] == treatment) & (res["metric"] == g)].iloc[-1]
            worse = gr["abs_diff"] < 0 if bad == "decrease" else gr["abs_diff"] > 0
            guard_bad |= bool(worse and gr["p_value"] < cfg.alpha)
        if sig and p["abs_diff"] > 0:
            decisions[treatment] = "hold" if guard_bad else "ship"
        elif sig and p["abs_diff"] < 0:
            decisions[treatment] = "no_ship"
        else:
            decisions[treatment] = "inconclusive"
    return Readout(cfg, srm, res, decisions)


def to_markdown(readout: Readout) -> str:
    cfg = readout.config
    s = readout.srm
    lines = ["## Validity", ""]
    lines.append(
        f"Sample ratio check: observed {s.observed}, expected {[round(e) for e in s.expected]}, "
        f"chi2 = {s.chi2:.2f}, p = {s.p_value:.3g} -> "
        + ("**MISMATCH, results not trustworthy**" if s.mismatch else "no mismatch")
    )
    lines += ["", "## Results", ""]
    cols = [
        "treatment",
        "metric",
        "role",
        "method",
        "control_mean",
        "treatment_mean",
        "rel_diff",
        "rel_ci_low",
        "rel_ci_high",
        "p_value",
    ]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "---|" * len(cols))
    for _, r in readout.results.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if c.startswith("rel_"):
                vals.append(f"{v:+.2%}" if np.isfinite(v) else "n/a")
            elif c == "p_value":
                vals.append(f"{v:.2g}")
            elif isinstance(v, (float, np.floating)):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    lines += ["", "## Decision", ""]
    for t, d in readout.decisions.items():
        lines.append(f"- **{t}** vs {cfg.control}: `{d}`")
    return "\n".join(lines)
