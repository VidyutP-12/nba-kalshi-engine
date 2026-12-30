"""Chart how one player's points, rebounds and assists are spread out over a season.

Usage (from the project root, venv active):
    python scripts/plot_player.py                                  # Cooper Flagg, 2025-26
    python scripts/plot_player.py "Tyrese Maxey" --season 2026-27

Bars show what really happened. The dots show what a Poisson distribution
with the same average expects. Where they disagree, Poisson is a bad model.
The chart is saved in reports/generated/ (not tracked by Git).
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to a file; no window needed
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter

from nba_kalshi.config import PROJECT_ROOT, load_settings
from nba_kalshi.models.distributions import poisson_pmf
from nba_kalshi.storage.db import connect

# column, label, bin width (points are grouped in 5s because single values are too sparse)
STATS = (("pts", "Points", 5), ("reb", "Rebounds", 1), ("ast", "Assists", 1))
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"


def draw(ax, values: list[int], label: str, width: int) -> None:
    """One panel: share of games per bin (bars) against Poisson (dots)."""
    mean, variance = statistics.mean(values), statistics.variance(values)
    starts = range(0, max(values) + 1, width)
    actual = [sum(s <= v < s + width for v in values) / len(values) for s in starts]
    expected = [sum(poisson_pmf(k, mean) for k in range(s, s + width)) for s in starts]
    x = range(len(starts))

    ax.bar(x, actual, width=0.85, color=BLUE, label="Actual games")
    ax.plot(x, expected, "o-", color=ORANGE, markersize=7, linewidth=2,
            markeredgecolor="white", label="Poisson with the same average")
    step = 1 if len(starts) <= 12 else 2
    ax.set_xticks(list(x)[::step], [f"{s}-{s + width - 1}" if width > 1 else str(s) for s in starts][::step],
                  rotation=45 if width > 1 else 0)
    ax.set_title(f"{label}\nmean {mean:.1f}, variance {variance:.1f}", loc="left", fontsize=11, color=INK)
    ax.set_xlabel(f"{label} in a game", color=MUTED)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("player", nargs="?", default="Cooper Flagg")
    parser.add_argument("--season", default="2025-26")
    args = parser.parse_args(argv)

    conn = connect(load_settings().db_path)
    rows = conn.execute(
        "SELECT pts, reb, ast FROM player_game_logs WHERE player_name = ? AND season = ?",
        (args.player, args.season),
    ).fetchall()
    conn.close()
    if len(rows) < 10:
        print(f"Only {len(rows)} games found for {args.player!r} in {args.season}. Check the spelling.")
        return 1

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, (column, label, width) in zip(axes, STATS):
        draw(ax, [row[column] for row in rows], label, width)
    axes[0].set_ylabel("Share of games", color=MUTED)
    fig.suptitle(f"{args.player}, {args.season} ({len(rows)} games)", x=0.01, ha="left",
                 fontsize=14, fontweight="bold", color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncols=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    path: Path = PROJECT_ROOT / "reports" / "generated" / f"{args.player.replace(' ', '_')}_{args.season}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
