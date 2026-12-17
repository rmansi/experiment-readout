"""Shared matplotlib style for report figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, INK2 = "#9c9c9c", "#191919", "#666666"


def style(ax, title: str | None = None) -> None:
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=INK2, labelsize=8)
    if title:
        ax.set_title(title, fontsize=10, color=INK, loc="left")


def forest(ax, labels, est, lo, hi, colors, xlabel, pct=True):
    """Horizontal point-and-interval plot, first label on top."""
    import numpy as np

    y = np.arange(len(labels))[::-1]
    for yi, e, a, b, c in zip(y, est, lo, hi, colors):
        ax.plot([a, b], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot([e], [yi], "o", color=c, ms=8, mec="white", mew=2)
        ax.text(b, yi + 0.18, f" {e:+.1%}" if pct else f" {e:+.3f}", fontsize=8, color=INK, va="bottom")
    ax.axvline(0, color=GRAY, lw=1, ls="--")
    ax.set_yticks(y, labels, fontsize=8, color=INK)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.set_xlabel(xlabel, fontsize=8, color=INK2)
    if pct:
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    style(ax)
    return plt
