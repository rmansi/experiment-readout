"""Readout of the Hillstrom e-mail experiment.

64,000 customers who bought in the last year were randomized to a men's
merchandise e-mail, a women's merchandise e-mail, or no e-mail, and tracked
for two weeks. Question: should we send an e-mail, which one, and to whom?

Writes reports/hillstrom.md and reports/figures/hillstrom_*.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plotting import BLUE, ORANGE, forest, style

from expkit import (
    ExperimentConfig,
    bootstrap_diff,
    holm,
    mde_means,
    mde_proportions,
    ratio_metric_delta,
    run_readout,
    segment_effects,
    to_markdown,
    welch_ttest,
)
from expkit.segments import segment_effects_table

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"

CONTROL, MENS, WOMENS = "No E-Mail", "Mens E-Mail", "Womens E-Mail"
LABEL = {MENS: "Men's e-mail", WOMENS: "Women's e-mail"}


def load() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "hillstrom.csv.gz")
    df["purchased"] = np.select(
        [(df.mens == 1) & (df.womens == 1), df.mens == 1, df.womens == 1],
        ["both", "mens only", "womens only"],
        "neither",
    )
    df["customer_type"] = np.where(df.newbie == 1, "new (first purchase < 12 mo)", "returning")
    return df


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    out = ["# Hillstrom e-mail experiment: readout", ""]
    out += [
        "**Question.** Should we e-mail customers, and if so which campaign and to whom?",
        "",
        f"**Data.** {len(df):,} customers who purchased in the last 12 months, randomized to "
        "three arms (men's e-mail, women's e-mail, no e-mail) and followed for two weeks. "
        "Outcomes: site visit, purchase (conversion), and spend in dollars. "
        "Source: Kevin Hillstrom, MineThatData E-Mail Analytics Challenge (2008).",
        "",
        "**Pre-registered plan.** Primary metric: spend per customer (revenue is the business goal). "
        "Secondary: visit and conversion rates. Both campaigns are compared with no e-mail, with "
        "Holm correction across the two comparisons, then with each other. alpha = 0.05.",
        "",
    ]

    summary_at = len(out)

    # --- design: what could this experiment detect? -------------------------------
    c = df[df.segment == CONTROL]
    n = len(c)
    out += ["## 1. Design check: minimum detectable effects", ""]
    out += ["With about 21,300 customers per arm, 80% power and a two-sided alpha of 0.05:", ""]
    out += ["| metric | control baseline | MDE (absolute) | MDE (relative) |", "|---|---|---|---|"]
    for m, binary in [("visit", True), ("conversion", True), ("spend", False)]:
        base = c[m].mean()
        mde = mde_proportions(base, n, n) if binary else mde_means(c[m].std(ddof=1), n, n)
        out.append(f"| {m} | {base:.4f} | {mde:.4f} | {mde / base:.1%} |")
    out += [
        "",
        "Conversion is rare (0.57%), so only effects of roughly +30% or more were detectable. "
        "Spend is heavy-tailed (99% zeros), so its MDE is large too. Visit is the most sensitive metric.",
        "",
    ]

    # --- readout ----------------------------------------------------------------------
    cfg = ExperimentConfig(
        arm_col="segment",
        control=CONTROL,
        treatments=[MENS, WOMENS],
        primary="spend",
        secondary=["visit", "conversion"],
        binary_metrics=["visit", "conversion"],
        expected_split={CONTROL: 1, MENS: 1, WOMENS: 1},
        adjust_covariates=["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"],
    )
    r = run_readout(df, cfg)
    out += ["## 2. Validity and results vs no e-mail", "", to_markdown(r).replace("## ", "### "), ""]
    out += [
        "`regression_adjusted` is the Lin (2013) estimator with all seven pre-treatment covariates. "
        "It barely moves the standard errors here (see section 5).",
        "",
    ]

    # figure: relative lift with CIs, unadjusted
    labels, est, lo, hi, colors = [], [], [], [], []
    base = r.results[r.results.method.isin(["welch_t", "two_prop_z"])]
    for metric in ["spend", "visit", "conversion"]:
        for t, col in [(MENS, BLUE), (WOMENS, ORANGE)]:
            row = base[(base.treatment == t) & (base.metric == metric)].iloc[0]
            labels.append(f"{metric}: {LABEL[t]}")
            est.append(row.rel_diff)
            lo.append(row.rel_ci_low)
            hi.append(row.rel_ci_high)
            colors.append(col)
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    forest(ax, labels, est, lo, hi, colors, "relative lift vs no e-mail (95% CI, delta method)")
    style(ax, "Both e-mails lift every metric; the men's e-mail lifts more")
    fig.tight_layout()
    fig.savefig(FIG / "hillstrom_lift.png")
    plt.close(fig)
    out += ["![lift by arm](figures/hillstrom_lift.png)", ""]

    # --- head to head --------------------------------------------------------------------
    m_, w_ = df[df.segment == MENS], df[df.segment == WOMENS]
    h2h = {metric: welch_ttest(w_[metric], m_[metric]) for metric in ["spend", "visit", "conversion"]}
    adj = dict(zip(h2h, holm([x.p_value for x in h2h.values()])))
    out += ["## 3. Which e-mail? Men's vs women's head to head", ""]
    out += [
        "| metric | women's | men's | men's minus women's | 95% CI | p (Holm, 3 metrics) |",
        "|---|---|---|---|---|---|",
    ]
    for metric, x in h2h.items():
        out.append(
            f"| {metric} | {x.control_mean:.4f} | {x.treatment_mean:.4f} | {x.abs_diff:+.4f} "
            f"| {x.abs_ci_low:+.4f} to {x.abs_ci_high:+.4f} | {adj[metric]:.2g} |"
        )
    out.append("")

    # --- robustness ------------------------------------------------------------------
    out += ["## 4. Robustness checks on spend", ""]
    out += [
        "Spend is 99% zeros with a long right tail, so the normal-approximation CI is checked "
        "against a 5,000-draw bootstrap:",
        "",
        "| comparison | Welch 95% CI | bootstrap 95% CI |",
        "|---|---|---|",
    ]
    for t in [MENS, WOMENS]:
        tt = df[df.segment == t]
        w = welch_ttest(c.spend, tt.spend)
        b = bootstrap_diff(c.spend.to_numpy(), tt.spend.to_numpy(), n_boot=5000, seed=7)
        out.append(
            f"| {t} vs none | {w.abs_ci_low:+.3f} to {w.abs_ci_high:+.3f} "
            f"| {b.abs_ci_low:+.3f} to {b.abs_ci_high:+.3f} |"
        )
    out += ["", "They agree to within a few cents, so the t-based inference is fine at this sample size.", ""]
    out += [
        "**Visit quality.** More visits could just mean more low-intent clicks. Spend per visit is a "
        "ratio metric whose unit (a visit) is not the randomization unit (a customer), so its variance "
        "comes from the delta method:",
        "",
        "| comparison | spend per visit, control | spend per visit, e-mail | relative change | 95% CI | p |",
        "|---|---|---|---|---|---|",
    ]
    for t in [MENS, WOMENS]:
        tt = df[df.segment == t]
        x = ratio_metric_delta(c.spend, c.visit, tt.spend, tt.visit)
        out.append(
            f"| {t} vs none | ${x.control_mean:.2f} | ${x.treatment_mean:.2f} | {x.rel_diff:+.1%} "
            f"| {x.rel_ci_low:+.1%} to {x.rel_ci_high:+.1%} | {x.p_value:.2g} |"
        )
    out += [
        "",
        "Spend per visit is not lower in either e-mail arm, so the extra visits are not lower-value "
        "visits (the confidence intervals are wide, so a moderate drop can't be ruled out).",
        "",
    ]

    # --- variance reduction --------------------------------------------------------
    vr = r.results[r.results.method == "regression_adjusted"][["treatment", "metric"]].copy()
    base_se = r.results[r.results.method.isin(["welch_t", "two_prop_z"])].set_index(["treatment", "metric"])[
        "std_error"
    ]
    adj_se = r.results[r.results.method == "regression_adjusted"].set_index(["treatment", "metric"])["std_error"]
    vr["variance_reduction"] = [1 - (adj_se[k] / base_se[k]) ** 2 for k in zip(vr.treatment, vr.metric)]
    corr = (
        df[["history", "recency", "visit", "conversion", "spend"]]
        .corr()
        .loc[["history", "recency"], ["visit", "conversion", "spend"]]
    )
    out += ["## 5. Variance reduction: why CUPED doesn't help here", ""]
    out += ["| treatment | metric | variance reduction from regression adjustment |", "|---|---|---|"]
    for row in vr.itertuples():
        out.append(f"| {row.treatment} | {row.metric} | {row.variance_reduction:.1%} |")
    out += [
        "",
        "CUPED's variance reduction is about the squared correlation between the covariate and "
        "the outcome. Correlations with the outcomes are tiny:",
        "",
        corr.round(3).to_markdown(),
        "",
        "Pre-period spend (`history`) is a 12-month total while the outcome is a two-week window, "
        "so it explains under 1% of the variance. CUPED pays off when the pre-period metric is the "
        "same metric over a comparable window (see the Criteo readout, where it does).",
        "",
    ]

    # --- heterogeneous effects -------------------------------------------------------
    out += ["## 6. Who responds? Effects by segment", ""]
    out += [
        "Segment cuts are exploratory: p-values are Benjamini-Hochberg adjusted within each table, and "
        "Cochran's Q tests whether effects actually differ across segments.",
        "",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), dpi=150, sharex=True)
    for ax, t, col in [(axes[0], MENS, BLUE), (axes[1], WOMENS, ORANGE)]:
        seg, het = segment_effects(df, "purchased", "spend", "segment", CONTROL, t)
        out += [
            f"**{t}, spend, by past purchase category** (Cochran's Q p = {het['p_value']:.2g}, I^2 = {het['i2']:.0%})",
            "",
        ]
        out += [segment_effects_table(seg), ""]
        seg = seg.sort_values("segment")
        forest(
            ax,
            list(seg.segment),
            seg.abs_diff,
            seg.ci_low,
            seg.ci_high,
            [col] * len(seg),
            "spend lift per customer, $ (95% CI)",
            pct=False,
        )
        ax.set_title(LABEL[t], fontsize=10, loc="left")
    fig.suptitle("Spend lift by what the customer bought before", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "hillstrom_segments.png")
    plt.close(fig)
    out += ["![segment effects](figures/hillstrom_segments.png)", ""]

    for col in ["channel", "customer_type"]:
        seg, het = segment_effects(df, col, "spend", "segment", CONTROL, MENS)
        out += [
            f"**{MENS}, spend, by {col}** (Cochran's Q p = {het['p_value']:.2g})",
            "",
            segment_effects_table(seg),
            "",
        ]

    mens_spend = r.results[(r.results.treatment == MENS) & (r.results.metric == "spend")].iloc[0]
    wom_spend = r.results[(r.results.treatment == WOMENS) & (r.results.metric == "spend")].iloc[0]
    summary = [
        "## Summary",
        "",
        f"- **The experiment is valid.** Arm sizes match the 1:1:1 design (SRM p = {r.srm.p_value:.2f}).",
        f"- **Both e-mails pay off.** Spend per customer rose {mens_spend.rel_diff:+.0%} with the men's e-mail "
        f"(95% CI {mens_spend.rel_ci_low:+.0%} to {mens_spend.rel_ci_high:+.0%}) and {wom_spend.rel_diff:+.0%} "
        f"with the women's ({wom_spend.rel_ci_low:+.0%} to {wom_spend.rel_ci_high:+.0%}), significant after "
        "Holm correction. Visits and purchases rose too.",
        f"- **The men's e-mail wins head to head**: +${h2h['spend'].abs_diff:.2f} spend per customer "
        f"(95% CI +${h2h['spend'].abs_ci_low:.2f} to +${h2h['spend'].abs_ci_high:.2f}), and more visits and purchases.",
        "- **Recommendation: send the men's e-mail to all customers.** The women's e-mail only shows a clear "
        "lift for customers who previously bought only women's items, and the men's e-mail lifts that group "
        "just as much. Effects do not differ significantly across segments (all Cochran's Q p > 0.15), so "
        "segment targeting would need a follow-up test to justify it.",
        "- **Methods notes.** The bootstrap confirms the t-based intervals on heavy-tailed spend. The delta "
        "method shows the extra visits are not lower-value visits. Covariate adjustment cuts variance by "
        "under 3% here, because 12-month purchase history barely predicts two-week behavior.",
        "",
    ]
    out[summary_at:summary_at] = summary

    (REPORTS / "hillstrom.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
