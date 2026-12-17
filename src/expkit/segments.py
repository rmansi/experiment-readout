"""Treatment effects by segment, with FDR control and a heterogeneity test.

Slicing by many segments makes some look significant by chance, so each
segment's p-value is BH-adjusted, and Cochran's Q tests whether the effects
actually differ across segments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from .multiple import benjamini_hochberg
from .stats import welch_ttest


def segment_effects(
    df: pd.DataFrame,
    segment_col: str,
    metric: str,
    arm_col: str,
    control: str,
    treatment: str,
    alpha: float = 0.05,
    min_size: int = 100,
) -> tuple[pd.DataFrame, dict]:
    rows = []
    for seg, g in df.groupby(segment_col, observed=True):
        c = g.loc[g[arm_col] == control, metric]
        t = g.loc[g[arm_col] == treatment, metric]
        if len(c) < min_size or len(t) < min_size:
            continue
        r = welch_ttest(c, t, alpha)
        rows.append(
            {
                "segment": seg,
                "n_control": r.n_control,
                "n_treatment": r.n_treatment,
                "control_mean": r.control_mean,
                "treatment_mean": r.treatment_mean,
                "abs_diff": r.abs_diff,
                "ci_low": r.abs_ci_low,
                "ci_high": r.abs_ci_high,
                "rel_diff": r.rel_diff,
                "std_error": r.std_error,
                "p_value": r.p_value,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out, {"q": float("nan"), "df": 0, "p_value": float("nan")}
    out["q_value"] = benjamini_hochberg(out["p_value"])
    out["significant_fdr"] = out["q_value"] < alpha

    # Cochran's Q: do segment effects differ more than their SEs allow?
    w = 1 / out["std_error"] ** 2
    pooled = float((w * out["abs_diff"]).sum() / w.sum())
    q = float((w * (out["abs_diff"] - pooled) ** 2).sum())
    k = len(out) - 1
    het = {
        "pooled_effect": pooled,
        "q": q,
        "df": k,
        "p_value": float(sps.chi2.sf(q, k)) if k > 0 else float("nan"),
        "i2": float(max(0.0, (q - k) / q)) if q > 0 else 0.0,
    }
    return out, het


def segment_effects_table(out: pd.DataFrame, fmt: str = "{:.4f}") -> str:
    """Markdown table for reports."""
    if out.empty:
        return "_no segments large enough_"
    cols = ["segment", "n_control", "n_treatment", "abs_diff", "ci_low", "ci_high", "rel_diff", "p_value", "q_value"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in out.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if c == "rel_diff":
                vals.append(f"{v:+.1%}" if np.isfinite(v) else "n/a")
            elif isinstance(v, (float, np.floating)):
                vals.append(fmt.format(v))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)
