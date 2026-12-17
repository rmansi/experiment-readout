"""Readout of the Criteo uplift experiment at full scale (13.98M users).

Criteo randomized users into an advertising campaign (treatment, 85%) or a
hold-out that saw no ads from it (control, 15%). Outcomes are site visit and
conversion. Features f0-f11 are pre-treatment user features (anonymized).

This readout focuses on what changes at scale and with real ad delivery:
an unbalanced split, non-compliance (most treated users never saw an ad),
ML-based variance reduction (CUPAC), and continuous monitoring.

Writes reports/criteo.md and reports/figures/criteo_*.png.
"""

import time
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
from plotting import BLUE, GRAY, INK, INK2, ORANGE, forest, style
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression

from expkit import (
    always_valid_pvalues,
    assignment_auc,
    covariate_balance,
    cumulative_looks,
    cupac,
    mde_proportions,
    proportion_ztest,
    srm_check,
    stratified_diff,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
FEATURES = [f"f{i}" for i in range(12)]


def load():
    con = duckdb.connect()
    path = str(ROOT / "data" / "criteo" / "*.parquet")
    tbl = con.sql(f"select * from read_parquet('{path}')").fetchnumpy()
    X = np.column_stack([tbl[f].astype(np.float32) for f in FEATURES])
    return (
        X,
        tbl["treatment"].astype(np.int8),
        tbl["visit"].astype(np.int8),
        tbl["conversion"].astype(np.int8),
        tbl["exposure"].astype(np.int8),
    )


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X, t, visit, conv, expo = load()
    tb = t.astype(bool)
    n, n_t, n_c = len(t), int(tb.sum()), int((~tb).sum())
    out = ["# Criteo ad campaign experiment: readout at 14M users", ""]
    out += [
        "**Question.** Does the ad campaign cause more site visits and conversions, by how much, and how big is the "
        "effect on users who actually saw an ad?",
        "",
        f"**Data.** {n:,} users randomized 85/15 into the campaign or a hold-out. Outcomes: visit and conversion. "
        "Features f0 to f11 are anonymized pre-treatment user features. Source: Criteo AI Lab, "
        "*A Large Scale Benchmark for Uplift Modeling* (AdKDD 2018), dataset v2.1.",
        "",
    ]
    summary_at = len(out)

    # 1. design
    p_v = visit[~tb].mean()
    p_c = conv[~tb].mean()
    mde_v = mde_proportions(p_v, n_c, n_t)
    mde_c = mde_proportions(p_c, n_c, n_t)
    half = n // 2
    mde_v_bal = mde_proportions(p_v, half, n - half)
    out += ["## 1. Design: what an 85/15 split costs", ""]
    out += [
        "| metric | control rate | MDE at 85/15 | MDE if split 50/50 |",
        "|---|---|---|---|",
        f"| visit | {p_v:.4%} | {mde_v / p_v:.2%} relative | {mde_v_bal / p_v:.2%} relative |",
        f"| conversion | {p_c:.4%} | {mde_c / p_c:.2%} relative "
        f"| {mde_proportions(p_c, half, n - half) / p_c:.2%} relative |",
        "",
        f"A small hold-out keeps more users in the campaign, but the variance of the estimate grows with "
        f"1/n_control + 1/n_treatment. Here the 85/15 split needs "
        f"{(1 / n_c + 1 / n_t) / (1 / half + 1 / (n - half)):.2f}x the traffic of a 50/50 split for the same MDE.",
        "",
    ]

    # 2. validity
    srm = srm_check([n_c, n_t], [0.15, 0.85])
    bal = covariate_balance(X[~tb], X[tb], FEATURES)
    auc, auc_p = assignment_auc(X, t, seed=3)
    n_bad = int(bal["imbalanced"].sum())
    out += ["## 2. Validity: the sample ratio passes, covariate balance does not", ""]
    out += [
        f"- **Sample ratio:** {n_c:,} control / {n_t:,} treatment vs 15/85 expected, p = {srm.p_value:.3f}. "
        "No mismatch, but the published file was subsampled to the documented ratio, so this passes by construction.",
        f"- **No exposure in control:** {int(expo[~tb].sum())} control users saw an ad.",
        f"- **Covariate balance fails.** {n_bad} of 12 pre-treatment features differ between arms after Bonferroni "
        f"correction. The largest standardized difference is {bal.smd.abs().max():.3f}: that passes the common "
        f"|SMD| < 0.1 rule of thumb, but chance alone would give about {bal.chance_smd_scale.iloc[0]:.4f} at this "
        f"size, so it is about {bal.smd.abs().max() / bal.chance_smd_scale.iloc[0]:.0f} standard errors out.",
        f"- **Assignment is predictable.** A gradient-boosted classifier predicts treatment from the features with a "
        f"held-out AUC of {auc:.4f} (p = {auc_p:.1g} against 0.5). Under clean randomization it would be 0.5.",
        "",
        "| feature | SMD (treatment - control) | Bonferroni p |",
        "|---|---|---|",
    ]
    for r in bal.sort_values("smd", key=abs, ascending=False).itertuples():
        out.append(f"| {r.covariate} | {r.smd:+.4f} | {r.p_bonferroni:.1g} |")
    out += [
        "",
        "**Why.** Criteo's documentation says the dataset was *assembled from several incrementality tests*. Each test "
        "is randomized, but if tests differ in their treatment share and their baseline visit rate, pooling them "
        "makes assignment correlated with the user features (which carry the test's population) and with the "
        "outcome: a Simpson's paradox setup. The test ID is not released, so it can't be stratified on directly.",
        "",
    ]

    # 3. effect estimates, naive and adjusted
    rng_ps = np.random.default_rng(5)
    fold = rng_ps.integers(0, 2, n)
    ps = np.empty(n)
    for k in range(2):
        train = np.flatnonzero(fold != k)
        train = rng_ps.choice(train, 1_000_000, replace=False)
        clf = HistGradientBoostingClassifier(max_iter=150, random_state=k).fit(X[train], tb[train])
        ps[fold == k] = clf.predict_proba(X[fold == k])[:, 1]
    strata = np.digitize(ps, np.quantile(ps, np.linspace(0, 1, 21)[1:-1]))

    out += ["## 3. Effect of the campaign: naive vs adjusted", ""]
    out += [
        "If assignment depends on features, comparing means is biased; conditioning on the features removes the "
        "part of that bias the features capture. Three adjusted estimators, all cross-fitted so no user is scored by a "
        "model trained on them:",
        "",
        "- **Propensity strata:** predict P(treatment | features), cut into 20 equal-size strata, and average "
        "the within-stratum differences.",
        "- **CUPAC** (Li, Tang and Bauman, DoorDash 2020): predict the outcome from features and use it as the CUPED "
        "covariate. Linear and gradient-boosted versions.",
        "",
        "| metric | method | absolute lift | 95% CI | relative lift | std. error |",
        "|---|---|---|---|---|---|",
    ]
    est_rows, itt, adj_est = [], {}, {}
    for name, y in [("visit", visit), ("conversion", conv)]:
        r0 = proportion_ztest(int(y[~tb].sum()), n_c, int(y[tb].sum()), n_t)
        itt[name] = r0
        base = r0.control_mean
        rows = [("unadjusted", r0.abs_diff, r0.abs_ci_low, r0.abs_ci_high, r0.std_error, None)]
        st = stratified_diff(y, tb, strata)
        rows.append(("propensity strata (20)", st["abs_diff"], st["ci_low"], st["ci_high"], st["std_error"], None))
        adj_est[name] = st
        for label, model in [("CUPAC, linear", LinearRegression()), ("CUPAC, gradient boosting", None)]:
            a = cupac(y, t, X, model=model, fit_rows=1_000_000, seed=1)
            r = a.result
            rows.append((label, r.abs_diff, r.abs_ci_low, r.abs_ci_high, r.std_error, a.variance_reduction))
        for label, d, lo, hi, se, _ in rows:
            out.append(f"| {name} | {label} | {d:+.5f} | {lo:+.5f} to {hi:+.5f} | {d / base:+.1%} | {se:.6f} |")
            est_rows.append((name, label, d / base, lo / base, hi / base))
    out += [
        "",
        "Every method agrees the campaign increases visits and conversions. They disagree on how much: once "
        "features are accounted for, the visit lift shrinks by about a third and the conversion lift by about a "
        "fifth, far outside the naive confidence interval. In a cleanly randomized test, adjustment narrows the "
        "interval but leaves the estimate where it was (compare the Hillstrom readout, where it moves by under "
        "1%). The adjusted numbers are the better estimate here, but they only remove imbalance the 12 features "
        "capture, so the honest readout is a **direction, not a size**: the effect is positive, roughly in the "
        "adjusted range, and pinning it down needs the test IDs for a properly stratified analysis.",
        "",
    ]

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    labels = [f"{m}: {lab}" for m, lab, *_ in est_rows]
    colors = [ORANGE if lab == "unadjusted" else BLUE for _, lab, *_ in est_rows]
    forest(
        ax,
        labels,
        [e[2] for e in est_rows],
        [e[3] for e in est_rows],
        [e[4] for e in est_rows],
        colors,
        "relative lift vs hold-out (95% CI)",
    )
    style(ax, "Adjusting for pre-treatment features shrinks the estimated lift")
    fig.tight_layout()
    fig.savefig(FIG / "criteo_adjustment.png")
    plt.close(fig)
    out += ["![naive vs adjusted](figures/criteo_adjustment.png)", ""]

    # 4. effect on exposed users
    expo_rate = expo[tb].mean()
    out += ["## 4. Effect per exposed user", ""]
    out += [
        f"Only {expo_rate:.1%} of users assigned to the campaign were shown an ad (auctions are lost, users leave). "
        "The lift above is the intent-to-treat (ITT) effect: *what running the campaign does*. Dividing by the "
        "exposure rate (the Wald estimator of the complier average causal effect) gives *what an impression does "
        "for users who get one*, assuming assignment only acts through exposure. The control arm had no exposure, "
        "so there are no always-takers.",
        "",
        "| metric | estimate used | ITT (absolute) | effect on exposed (absolute) | 95% CI |",
        "|---|---|---|---|---|",
    ]
    for name in ["visit", "conversion"]:
        for label, d, lo, hi in [
            ("unadjusted", itt[name].abs_diff, itt[name].abs_ci_low, itt[name].abs_ci_high),
            ("propensity strata", adj_est[name]["abs_diff"], adj_est[name]["ci_low"], adj_est[name]["ci_high"]),
        ]:
            out.append(
                f"| {name} | {label} | {d:+.4%} | {d / expo_rate:+.2%} "
                f"| {lo / expo_rate:+.2%} to {hi / expo_rate:+.2%} |"
            )
    out += [""]

    # 5. sequential monitoring
    rng = np.random.default_rng(11)
    order_c = rng.permutation(np.flatnonzero(~tb))
    order_t = rng.permutation(np.flatnonzero(tb))
    looks = 50
    fractions = np.geomspace(0.0001, 1, looks)
    nc_l, nt_l, d, v = cumulative_looks(conv[order_c], conv[order_t], fractions=fractions)
    tau = 0.001
    p_av = always_valid_pvalues(d, v, tau=tau)
    p_fixed = 2 * stats.norm.sf(np.abs(d) / np.sqrt(v))
    users = nc_l + nt_l
    stop = int(np.argmax(p_av < 0.05)) if (p_av < 0.05).any() else None

    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ax.plot(users, np.maximum(p_fixed, 1e-12), color=GRAY, lw=2, label="fixed-horizon p (invalid if peeked at)")
    ax.plot(users, np.maximum(p_av, 1e-12), color=BLUE, lw=2, label="mSPRT always-valid p")
    ax.axhline(0.05, color=ORANGE, lw=1, ls="--")
    ax.text(users[-1], 0.08, "alpha = 0.05", color=INK2, fontsize=8, va="bottom", ha="right")
    if stop is not None:
        ax.plot([users[stop]], [p_av[stop]], "o", color=BLUE, ms=8, mec="white", mew=2)
        ax.annotate(
            f"can stop at {users[stop]:,} users ({fractions[stop]:.2%} of the data)",
            (users[stop], p_av[stop]),
            xytext=(30, 22),
            arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8},
            textcoords="offset points",
            fontsize=8,
            color=INK,
        )
    ax.set_yscale("log")
    ax.set_ylim(1e-12, 1.5)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(
        plt.matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:g}k")
    )
    ax.set_xlabel(
        "users enrolled (log scale), simulated arrival order; p-values floored at 1e-12", fontsize=8, color=INK2
    )
    ax.set_ylabel("p-value (log scale)", fontsize=8, color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    style(ax, "Continuous monitoring of the conversion rate with always-valid p-values")
    fig.tight_layout()
    fig.savefig(FIG / "criteo_sequential.png")
    plt.close(fig)

    out += ["## 5. Continuous monitoring: when could we have stopped?", ""]
    out += [
        "The data has no timestamps, so arrival order is simulated by shuffling users within each arm, and the "
        f"conversion rate is checked at {looks} looks, spaced geometrically from 0.01% to 100% of users. "
        "The mixture SPRT (mSPRT, Johari et al. 2017) with "
        f"a N(0, {tau}^2) mixing distribution gives p-values that stay valid however often they are checked "
        "(validated on real A/A splits in [validation.md](validation.md): 1.2% false positives over 20 looks, "
        "against 24.5% for stopping at the first fixed-horizon p < 0.05). This section shows the monitoring "
        "method on the unadjusted conversion metric; the imbalance in section 2 applies to it as well.",
        "",
    ]
    first = int(np.argmax(p_fixed < 0.05))
    first_conversions = int(conv[order_c[: nc_l[first]]].sum() + conv[order_t[: nt_l[first]]].sum())
    if stop is not None:
        out += [
            f"The always-valid p-value crosses 0.05 at look {stop + 1} of {looks}, after {users[stop]:,} users "
            f"({fractions[stop]:.2%} of the full sample). The fixed-horizon p-value first dips under 0.05 at "
            f"{users[int(np.argmax(p_fixed < 0.05))]:,} users, with "
            f"{first_conversions}"
            " conversions in total, then rises back above it: stopping there is exactly the peeking error the "
            "validation measured. The always-valid p-value waits for enough evidence, and once it crosses it "
            "never needs to be taken back.",
            "",
        ]
    out += ["![sequential monitoring](figures/criteo_sequential.png)", ""]

    rv, rc = itt["visit"], itt["conversion"]
    av, ac = adj_est["visit"], adj_est["conversion"]
    summary = [
        "## Summary",
        "",
        "- **The data fails a randomization check, and the readout catches it.** The sample ratio matches the "
        f"design, but all 12 pre-treatment features are imbalanced between arms and a classifier predicts "
        f"assignment (AUC {auc:.3f}, p = {auc_p:.0g}). The likely cause is that the public file pools several "
        "separate tests with different treatment shares.",
        f"- **The campaign does increase visits and conversions,** under every estimator. The naive lift "
        f"({rv.rel_diff:+.1%} visits, {rc.rel_diff:+.1%} conversions) overstates it: adjusting for the features "
        f"gives {av['abs_diff'] / rv.control_mean:+.1%} and {ac['abs_diff'] / rc.control_mean:+.1%}.",
        "- **Decision:** treat the effect as positive but its size as unconfirmed, and get the per-test IDs to "
        "stratify properly before using these numbers for budget decisions.",
        f"- **Per exposed user:** only {expo_rate:.1%} of treated users saw an ad, so the effect of an impression "
        f"is about {1 / expo_rate:.0f}x the ITT effect.",
        "- **Methods shown at scale:** unequal-split power, balance testing beyond the |SMD| < 0.1 rule, "
        "propensity stratification, cross-fitted CUPAC, compliance-adjusted effects and always-valid sequential "
        "p-values, on 14M rows in about a minute on 4 CPU cores.",
        "",
    ]
    out[summary_at:summary_at] = summary
    (REPORTS / "criteo.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
