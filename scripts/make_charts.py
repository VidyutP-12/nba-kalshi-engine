"""Draw the charts in the README from this season's walk-forward backtest.

Usage (from the project root, venv active):
    python scripts/make_charts.py

Saves docs/images/calibration.png and docs/images/spread.png.
"""

from __future__ import annotations

import statistics
import sys
from datetime import date

import matplotlib

matplotlib.use("Agg")  # draw straight to a file; no window needed
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from nba_kalshi.config import PROJECT_ROOT, load_settings
from nba_kalshi.data.nba_stats import season_for_date
from nba_kalshi.evaluation.backtest import season_table, walk_forward
from nba_kalshi.evaluation.metrics import calibration_table
from nba_kalshi.storage.db import connect

LABELS = {"pts": "Points", "reb": "Rebounds", "ast": "Assists"}
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
FOLDER = PROJECT_ROOT / "docs" / "images"


def style(ax) -> None:
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)


def draw_calibration(questions: list[dict], season: str):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
    for ax, (stat, label) in zip(axes, LABELS.items()):
        rows = [q for q in questions if q["stat"] == stat]
        table = calibration_table([q["ours"] for q in rows], [q["won"] for q in rows])
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.2, linestyle=(0, (4, 4)))
        ax.plot([said for said, _, _ in table], [happened for _, happened, _ in table], "o-", color=BLUE,
                linewidth=2, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.set_title(label, loc="left", fontsize=11, color=INK)
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), aspect="equal")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("What we said", color=MUTED)
        style(ax)
    axes[0].set_ylabel("How often it happened", color=MUTED)
    axes[0].text(0.60, 0.42, "dashed line =\nperfect", color=MUTED, fontsize=9)
    fig.suptitle(f"When the model says 70%, does it happen 70% of the time? ({season})",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def draw_spread(games: list[dict], season: str):
    """Real spread of points around our predictions, against Poisson and our model."""
    rows = sorted((g for g in games if g["stat"] == "pts"), key=lambda g: g["mean"])
    size = max(len(rows) // 12, 1)
    groups = [rows[i:i + size] for i in range(0, len(rows) - size + 1, size)]
    x = [statistics.mean(g["mean"] for g in group) for group in groups]
    actual = [statistics.mean((g["actual"] - g["mean"]) ** 2 for g in group) for group in groups]
    ours = [statistics.mean(g["variance"] for g in group) for group in groups]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(x, x, color=MUTED, linewidth=2)
    ax.plot(x, ours, color=BLUE, linewidth=2)
    ax.plot(x, actual, "o", color=ORANGE, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
    ax.annotate("Poisson", (x[-1], x[-1]), xytext=(8, -4), textcoords="offset points", color=MUTED)
    ax.annotate("Our model", (x[-1], ours[-1]), xytext=(8, -4), textcoords="offset points", color=INK)
    ax.plot([], [], "o", color=ORANGE, markersize=9, label="Real games, grouped by predicted points")
    ax.legend(loc="upper left", frameon=False)
    ax.set(xlim=(0, x[-1] * 1.18), ylim=(0, max(*actual, *ours) * 1.2))
    ax.set_xlabel("Predicted points", color=MUTED)
    ax.set_ylabel("Variance of the actual result", color=MUTED)
    ax.set_title(f"Points vary far more than a Poisson model allows ({season})",
                 loc="left", fontsize=13, fontweight="bold", color=INK)
    style(ax)
    fig.tight_layout()
    return fig


def main() -> int:
    season = season_for_date(date.today())
    conn = connect(load_settings().db_path)
    table, _, _ = season_table(conn, season)
    conn.close()
    backtest = walk_forward(table, season)
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, fig in (("calibration", draw_calibration(backtest.questions, season)),
                      ("spread", draw_spread(backtest.games, season))):
        fig.savefig(FOLDER / f"{name}.png", dpi=130)
        plt.close(fig)
        print(f"Saved docs/images/{name}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
