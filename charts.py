"""
charts.py - Comparison charts for the AI Snake agents.

Author: Hoang Nguyen

Usage:
    python charts.py                          # reads results/evaluation/games.csv
    python charts.py --folder some/other/dir

Makes (in the same folder):
    score_comparison.png     average score per agent, with the best score marked
    score_distribution.png   spread of scores per agent (box plot)
    steps_comparison.png     average steps survived per agent
    death_causes.png         how each agent's games ended
    comparison_overview.png  all four charts on one page (for the report)
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Colors (one blue for single-measure charts, fixed order for categories).
BLUE = "#257de0"
INK = "#191919"
INK_LIGHT = "#666666"
GRID = "#e6e6e6"

# Death causes in a fixed order, each with its own color.
DEATH_ORDER = ["self", "wall", "starved", "board_full"]
DEATH_LABEL = {"self": "Hit itself", "wall": "Hit wall",
               "starved": "Starved (no food in time)", "board_full": "Filled board"}
DEATH_COLOR = {"self": "#257de0", "wall": "#f47230",
               "starved": "#00b894", "board_full": "#f2a600"}


# Read games.csv into a list of dicts.
def load_games(folder):
    rows = []
    with open(os.path.join(folder, "games.csv")) as f:
        for row in csv.DictReader(f):
            row["score"] = int(row["score"])
            row["steps"] = int(row["steps"])
            rows.append(row)
    return rows


# Group a column by agent: {agent: [values]}.
def by_agent(rows, column):
    groups = {}
    for row in rows:
        if row["agent"] not in groups:
            groups[row["agent"]] = []
        groups[row["agent"]].append(row[column])
    return groups


# Agents sorted by average score, best first.
def agent_order(rows):
    scores = by_agent(rows, "score")
    names = list(scores.keys())
    names.sort(key=lambda name: sum(scores[name]) / len(scores[name]), reverse=True)
    return names


# Shared look for every chart.
def style(ax, title, xlabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=INK_LIGHT)
    ax.tick_params(colors=INK_LIGHT, length=0)
    ax.tick_params(axis="y", colors=INK, labelsize=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# Chart 1: average score per agent, best score as a diamond.
def draw_score_comparison(ax, rows):
    names = agent_order(rows)
    scores = by_agent(rows, "score")
    ypos = list(range(len(names)))
    avgs = []
    bests = []
    for name in names:
        avgs.append(sum(scores[name]) / len(scores[name]))
        bests.append(max(scores[name]))

    ax.barh(ypos, avgs, height=0.55, color=BLUE, edgecolor="white", linewidth=2)
    ax.scatter(bests, ypos, marker="D", s=42, color=INK, zorder=3, label="Best score")
    # Label each bar with its average and best.
    for i in range(len(names)):
        ax.text(bests[i] + max(bests) * 0.02, ypos[i],
                "avg %.1f · best %d" % (avgs[i], bests[i]),
                va="center", fontsize=9, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, max(bests) * 1.35)
    style(ax, "Average score per game (bar) and best score (◆)", "Food eaten")


# Chart 2: spread of scores per agent.
def draw_score_distribution(ax, rows):
    names = agent_order(rows)
    scores = by_agent(rows, "score")
    data = []
    for name in names:
        data.append(scores[name])
    ax.boxplot(data, vert=False, widths=0.5, patch_artist=True,
               boxprops={"facecolor": "#cfe2f9", "edgecolor": BLUE, "linewidth": 1.5},
               medianprops={"color": INK, "linewidth": 2},
               whiskerprops={"color": BLUE, "linewidth": 1.5},
               capprops={"color": BLUE, "linewidth": 1.5},
               flierprops={"marker": "o", "markersize": 4, "markerfacecolor": BLUE,
                           "markeredgecolor": "white", "alpha": 0.7})
    ax.set_yticks(list(range(1, len(names) + 1)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    style(ax, "Score spread across games (box = middle 50%, line = median)", "Food eaten")


# Chart 3: average steps survived per agent.
def draw_steps_comparison(ax, rows):
    names = agent_order(rows)
    steps = by_agent(rows, "steps")
    ypos = list(range(len(names)))
    avgs = []
    for name in names:
        avgs.append(sum(steps[name]) / len(steps[name]))
    ax.barh(ypos, avgs, height=0.55, color=BLUE, edgecolor="white", linewidth=2)
    for i in range(len(names)):
        ax.text(avgs[i] + max(avgs) * 0.02, ypos[i], "%.0f" % avgs[i],
                va="center", fontsize=9, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, max(avgs) * 1.15)
    style(ax, "Average steps survived per game", "Moves")


# Chart 4: share of games ending each way, per agent.
def draw_death_causes(ax, rows):
    names = agent_order(rows)
    deaths = by_agent(rows, "death")
    ypos = list(range(len(names)))
    left = [0.0] * len(names)
    for cause in DEATH_ORDER:
        shares = []
        for name in names:
            shares.append(100.0 * deaths[name].count(cause) / len(deaths[name]))
        if sum(shares) == 0:
            continue
        ax.barh(ypos, shares, left=left, height=0.55, color=DEATH_COLOR[cause],
                edgecolor="white", linewidth=2, label=DEATH_LABEL[cause])
        # Write the percent inside segments that are wide enough.
        for i in range(len(names)):
            if shares[i] >= 10:
                ax.text(left[i] + shares[i] / 2, ypos[i], "%d%%" % round(shares[i]),
                        ha="center", va="center", fontsize=9, color=INK)
            left[i] += shares[i]
    ax.set_yticks(ypos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4,
              frameon=False, fontsize=9)
    style(ax, "How each agent's games ended", "Share of games (%)")


# Save one chart on its own.
def save_single(draw, rows, path, n_agents):
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.6 * n_agents))
    draw(ax, rows)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# Make every chart from games.csv in folder.
def make_all_charts(folder="results/evaluation"):
    rows = load_games(folder)
    n_agents = len(agent_order(rows))
    n_games = len(rows) // n_agents

    save_single(draw_score_comparison, rows, os.path.join(folder, "score_comparison.png"), n_agents)
    save_single(draw_score_distribution, rows, os.path.join(folder, "score_distribution.png"), n_agents)
    save_single(draw_steps_comparison, rows, os.path.join(folder, "steps_comparison.png"), n_agents)
    save_single(draw_death_causes, rows, os.path.join(folder, "death_causes.png"), n_agents + 0.6)

    # All four on one page.
    fig, axes = plt.subplots(2, 2, figsize=(16, 3 + 1.2 * n_agents))
    draw_score_comparison(axes[0][0], rows)
    draw_score_distribution(axes[0][1], rows)
    draw_steps_comparison(axes[1][0], rows)
    draw_death_causes(axes[1][1], rows)
    fig.suptitle("AI Snake - agent comparison (%d games each, 20x20 board)" % n_games,
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "comparison_overview.png"), dpi=150, facecolor="white")
    plt.close(fig)
    print("Saved charts to", folder + "/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Make comparison charts from games.csv")
    p.add_argument("--folder", default="results/evaluation")
    a = p.parse_args()
    make_all_charts(a.folder)
