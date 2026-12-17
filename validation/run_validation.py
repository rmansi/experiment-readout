"""Check that the methods do what they claim, on real data.

Uses the 21,306 customers in the Hillstrom *control* arm (no e-mail), so
nothing here depends on a simulated outcome distribution:

1. A/A tests: random 50/50 splits of identical users. Every method should
   flag a "significant" difference in about 5% of splits.
2. Peeking: the same A/A splits, checked at 20 interim looks. Stopping at
   the first fixed-horizon p < 0.05 inflates false positives; the mSPRT
   always-valid p-value should not.
3. Power: add the planned MDE to the treatment half of each split. The
   share of splits that detect it should be close to the planned 80%.
4. Variance reduction: how much CUPED with pre-period spend (``history``)
   shrinks the standard error on these users.

Writes reports/validation.md and reports/figures/validation_*.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from expkit import always_valid_pvalues, cumulative_looks, cuped, mde_means, welch_ttest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
SIMS = 2000
LOOKS = 20
rng = np.random.default_rng(2026)

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"


def wilson(k: int, n: int) -> tuple[float, float]:
    lo, hi = stats.binomtest(k, n).proportion_ci(method="wilson")
    return lo, hi


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "hillstrom.csv.gz")
    ctrl = df[df["segment"] == "No E-Mail"].reset_index(drop=True)
    n = len(ctrl)
    metrics = {
        "visit": ctrl["visit"].to_numpy(float),
        "conversion": ctrl["conversion"].to_numpy(float),
        "spend": ctrl["spend"].to_numpy(float),
    }
    history = ctrl["history"].to_numpy(float)

    # 1 + 4: A/A false positive rate and CUPED variance reduction
    fp = {m: 0 for m in metrics} | {"spend (CUPED)": 0}
    vr = []
    splits = []
    for _ in range(SIMS):
        idx = rng.permutation(n)
        a, b = idx[: n // 2], idx[n // 2 :]
        splits.append((a, b))
        for m, y in metrics.items():
            fp[m] += welch_ttest(y[a], y[b]).p_value < 0.05
        r = cuped(metrics["spend"][a], history[a], metrics["spend"][b], history[b])
        fp["spend (CUPED)"] += r.result.p_value < 0.05
        vr.append(r.variance_reduction)

    # 2: peeking on visit rate
    y = metrics["visit"]
    naive_fp = msprt_fp = 0
    for a, b in splits:
        _, _, d, v = cumulative_looks(y[a], y[b], looks=LOOKS)
        naive_p = 2 * stats.norm.sf(np.abs(d) / np.sqrt(v))
        naive_fp += (naive_p < 0.05).any()
        msprt_fp += always_valid_pvalues(d, v, tau=0.01)[-1] < 0.05

    # 3: power at the planned MDE for visit rate
    sd = y.std(ddof=1)
    mde = mde_means(sd, n // 2, n - n // 2)
    detected = 0
    for a, b in splits:
        yb = y[b].copy()
        # add the effect by turning a random share of non-visitors into visitors
        flip_p = mde / (1 - yb.mean())
        yb[(yb == 0) & (rng.random(len(yb)) < flip_p)] = 1
        detected += welch_ttest(y[a], yb).p_value < 0.05

    rows = []
    for m, k in fp.items():
        lo, hi = wilson(k, SIMS)
        rows.append(("A/A, fixed horizon", m, k / SIMS, lo, hi, "0.05"))
    for name, k in [
        ("A/A, stop at first p<0.05 over 20 looks", naive_fp),
        ("A/A, mSPRT always-valid p over 20 looks", msprt_fp),
    ]:
        lo, hi = wilson(k, SIMS)
        rows.append((name, "visit", k / SIMS, lo, hi, "0.05"))
    lo, hi = wilson(detected, SIMS)
    rows.append((f"Power at planned MDE (+{mde:.4f} abs visit rate)", "visit", detected / SIMS, lo, hi, "0.80"))
    table = pd.DataFrame(rows, columns=["check", "metric", "observed", "ci_low", "ci_high", "target"])

    # figure: false positive rates
    fpr = table[table["target"] == "0.05"].reset_index(drop=True)
    labels = [f"{r.metric}\n{r.check.replace('A/A, ', '')}" for r in fpr.itertuples()]
    colors = [ORANGE if "stop at first" in c else BLUE for c in fpr["check"]]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    ypos = np.arange(len(fpr))[::-1]
    ax.barh(ypos, fpr["observed"], color=colors, height=0.55)
    ax.errorbar(
        fpr["observed"],
        ypos,
        xerr=[fpr["observed"] - fpr["ci_low"], fpr["ci_high"] - fpr["observed"]],
        fmt="none",
        ecolor=INK2,
        elinewidth=1,
        capsize=3,
    )
    ax.axvline(0.05, color=GRAY, lw=1, ls="--")
    ax.text(0.052, ypos[-1] - 0.45, "nominal 5%", color=INK2, fontsize=8, va="center")
    for yv, v, hi in zip(ypos, fpr["observed"], fpr["ci_high"]):
        ax.text(hi + 0.005, yv, f"{v:.1%}", va="center", fontsize=8, color=INK)
    ax.set_yticks(ypos, labels, fontsize=8, color=INK)
    ax.set_xlabel("share of A/A splits called significant (95% Wilson CI)", fontsize=8, color=INK2)
    ax.set_ylim(-0.8, len(fpr) - 0.4)
    ax.set_xlim(0, max(0.3, fpr["ci_high"].max() + 0.05))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_title(
        f"False positive rate on {SIMS:,} real A/A splits (Hillstrom control arm, n={n:,})",
        fontsize=10,
        color=INK,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(FIG / "validation_false_positives.png")

    md = [
        "# Method validation",
        "",
        f"Real-data checks on the {n:,} customers in the Hillstrom control arm, {SIMS:,} random splits each. "
        "Produced by `validation/run_validation.py`.",
        "",
        "| check | metric | observed | 95% CI | target |",
        "|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        md.append(
            f"| {r.check} | {r.metric} | {r.observed:.1%} | {r.ci_low:.1%} to {r.ci_high:.1%} | {float(r.target):.0%} |"
        )
    md += [
        "",
        f"CUPED with pre-period spend (`history`) cut the variance of the spend estimate by "
        f"{np.mean(vr):.1%} on average (theta estimated on the pooled sample).",
        "",
        "![false positive rates](figures/validation_false_positives.png)",
    ]
    (REPORTS / "validation.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
