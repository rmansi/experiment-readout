"""Experiment readout app.

Upload a CSV with one row per randomization unit (arm column + metric
columns), or load the Hillstrom e-mail test, and get the validity checks,
effect estimates and decision from expkit. A second tab is a power
calculator for planning the next test.

Run: streamlit run app/streamlit_app.py
"""

import io
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from expkit import (
    ExperimentConfig,
    mde_means,
    mde_proportions,
    run_readout,
    sample_size_means,
    sample_size_proportions,
    segment_effects,
)

HILLSTROM = "https://hillstorm1.s3.us-east-2.amazonaws.com/hillstorm_no_indices.csv.gz"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
ARM_COLORS = [BLUE, ORANGE, AQUA]

st.set_page_config(page_title="Experiment readout", layout="wide")
st.title("Experiment readout")


@st.cache_data
def load_example() -> pd.DataFrame:
    with urlopen(HILLSTROM) as r:
        return pd.read_csv(io.BytesIO(r.read()), compression="gzip")


readout_tab, power_tab = st.tabs(["Readout", "Plan a test (power)"])

with readout_tab:
    src = st.radio("Data", ["Example: Hillstrom e-mail test", "Upload CSV"], horizontal=True)
    if src == "Upload CSV":
        up = st.file_uploader("One row per randomization unit", type=["csv"])
        if up is None:
            st.stop()
        df = pd.read_csv(up)
    else:
        df = load_example()
    st.caption(f"{len(df):,} rows, {df.shape[1]} columns")

    cols = list(df.columns)
    c1, c2, c3 = st.columns(3)
    arm_col = c1.selectbox("Arm column", cols, index=cols.index("segment") if "segment" in cols else 0)
    arms = sorted(df[arm_col].astype(str).unique())
    if len(arms) > 10:
        st.error("That column has more than 10 values; pick the assignment column.")
        st.stop()
    df[arm_col] = df[arm_col].astype(str)
    control = c2.selectbox("Control arm", arms, index=arms.index("No E-Mail") if "No E-Mail" in arms else 0)
    treatments = c3.multiselect(
        "Treatment arms", [a for a in arms if a != control], default=[a for a in arms if a != control][:3]
    )
    numeric = [c for c in cols if c != arm_col and pd.api.types.is_numeric_dtype(df[c])]
    c4, c5, c6 = st.columns(3)
    primary = c4.selectbox("Primary metric", numeric, index=numeric.index("spend") if "spend" in numeric else 0)
    secondary = c5.multiselect(
        "Secondary metrics",
        [m for m in numeric if m != primary],
        default=[m for m in ["visit", "conversion"] if m in numeric and m != primary],
    )
    covariate = c6.selectbox(
        "CUPED covariate (pre-period only)",
        ["none", *numeric],
        index=(["none", *numeric].index("history") if "history" in numeric else 0),
    )
    if not treatments:
        st.stop()

    binary = [m for m in [primary, *secondary] if set(df[m].dropna().unique()) <= {0, 1}]
    cfg = ExperimentConfig(
        arm_col=arm_col,
        control=control,
        treatments=treatments,
        primary=primary,
        secondary=secondary,
        binary_metrics=binary,
        cuped_covariate=None if covariate == "none" else covariate,
    )
    r = run_readout(df, cfg)

    st.subheader("Validity")
    if r.srm.mismatch:
        st.error(f"Sample ratio mismatch (p = {r.srm.p_value:.2g}). Don't trust the results below.")
    else:
        st.success(f"No sample ratio mismatch against an equal split (p = {r.srm.p_value:.2g}).")

    st.subheader("Decision")
    for t, d in r.decisions.items():
        st.markdown(f"**{t}** vs {control}: `{d}`")
    st.caption("Ship: primary metric up, significant after Holm correction across arms, no guardrail hurt.")

    st.subheader("Results")
    show = r.results[
        [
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
    ]
    st.dataframe(
        show.style.format(
            {
                "control_mean": "{:.4f}",
                "treatment_mean": "{:.4f}",
                "rel_diff": "{:+.1%}",
                "rel_ci_low": "{:+.1%}",
                "rel_ci_high": "{:+.1%}",
                "p_value": "{:.2g}",
            }
        ),
        use_container_width=True,
    )

    base = r.results[r.results.method.isin(["welch_t", "two_prop_z"])]
    fig, ax = plt.subplots(figsize=(8, 0.6 + 0.4 * len(base)), dpi=120)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    y = np.arange(len(base))[::-1]
    for yi, row in zip(y, base.itertuples()):
        color = ARM_COLORS[treatments.index(row.treatment) % 3]
        ax.plot([row.rel_ci_low, row.rel_ci_high], [yi, yi], color=color, lw=2)
        ax.plot([row.rel_diff], [yi], "o", color=color, ms=7, mec="white", mew=2)
    ax.axvline(0, color=GRAY, lw=1, ls="--")
    ax.set_yticks(y, [f"{m}: {t}" for t, m in zip(base.treatment, base.metric)], fontsize=7)
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("relative lift vs control (95% CI)", fontsize=7, color=GRAY)
    ax.tick_params(colors=GRAY, labelsize=7)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRAY)
    for label in ax.get_yticklabels():
        label.set_color(GRAY)
    st.pyplot(fig, transparent=True)

    st.subheader("Segments (exploratory)")
    cat_cols = [c for c in cols if c != arm_col and df[c].nunique() <= 12]
    # text columns first: they are the natural segments (channel, region, plan)
    cat_cols.sort(key=lambda c: pd.api.types.is_numeric_dtype(df[c]))
    if cat_cols:
        s1, s2 = st.columns(2)
        seg_col = s1.selectbox("Segment by", cat_cols)
        seg_t = s2.selectbox("Treatment", treatments)
        seg, het = segment_effects(df, seg_col, primary, arm_col, control, seg_t)
        st.caption(f"Benjamini-Hochberg q-values. Cochran's Q for differing effects: p = {het['p_value']:.2g}")
        if not seg.empty:
            seg = seg[
                [
                    "segment",
                    "n_control",
                    "n_treatment",
                    "control_mean",
                    "treatment_mean",
                    "abs_diff",
                    "ci_low",
                    "ci_high",
                    "rel_diff",
                    "p_value",
                    "q_value",
                    "significant_fdr",
                ]
            ]
            st.dataframe(
                seg.style.format(
                    {
                        "control_mean": "{:.4f}",
                        "treatment_mean": "{:.4f}",
                        "abs_diff": "{:+.4f}",
                        "ci_low": "{:+.4f}",
                        "ci_high": "{:+.4f}",
                        "rel_diff": "{:+.1%}",
                        "p_value": "{:.2g}",
                        "q_value": "{:.2g}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

with power_tab:
    kind = st.radio("Metric type", ["Conversion rate", "Continuous (mean)"], horizontal=True)
    p1, p2, p3 = st.columns(3)
    alpha = p1.number_input("alpha (two-sided)", 0.001, 0.2, 0.05, 0.005, format="%.3f")
    power = p2.number_input("power", 0.5, 0.99, 0.8, 0.05)
    share_t = p3.slider("Share of traffic in treatment", 0.05, 0.95, 0.5, 0.05)
    ratio = share_t / (1 - share_t)
    if kind == "Conversion rate":
        q1, q2 = st.columns(2)
        base = q1.number_input("Baseline rate", 0.0001, 0.99, 0.05, 0.005, format="%.4f")
        lift = q2.number_input("Relative lift to detect", 0.001, 5.0, 0.05, 0.01, format="%.3f")
        n_c, n_t = sample_size_proportions(base, lift, alpha=alpha, power=power, ratio=ratio)
        st.metric("Users needed", f"{n_c + n_t:,}", help=f"{n_c:,} control, {n_t:,} treatment")
        daily = st.number_input("Eligible users per day", 1, 10_000_000, 20_000)
        st.write(f"About **{(n_c + n_t) / daily:.1f} days** of traffic.")
        mde = mde_proportions(base, n_c, n_t, alpha=alpha, power=power)
        st.caption(f"Check: MDE at that size = {mde / base:.2%} relative.")
    else:
        q1, q2 = st.columns(2)
        sd = q1.number_input("Standard deviation of the metric", 0.0001, 1e9, 10.0)
        mde_abs = q2.number_input("Absolute difference to detect", 0.0001, 1e9, 0.5)
        n_c, n_t = sample_size_means(sd, mde_abs, alpha=alpha, power=power, ratio=ratio)
        st.metric("Users needed", f"{n_c + n_t:,}", help=f"{n_c:,} control, {n_t:,} treatment")
        st.caption(f"Check: MDE at that size = {mde_means(sd, n_c, n_t, alpha=alpha, power=power):.4f}")
        st.info(
            "CUPED with a pre-period covariate correlated rho with the metric cuts the sample "
            "size by a factor of (1 - rho^2)."
        )
