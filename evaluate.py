"""
evaluate.py - Run every agent on the same games and log the results.

Author: Hoang Nguyen

Usage:
    python evaluate.py                 # 100 games per agent, then make charts
    python evaluate.py --games 30      # quicker run
    python evaluate.py --no-charts     # only write the CSV files

Every agent plays game 0, 1, 2, ... with the same seeds, so they all
see the same starting food. Agents only need a get_action(game) method.

Outputs (in results/evaluation/):
    games.csv      one row per game: agent, game, score, steps, death, ms per move
    summary.csv    one row per agent: average / best score, average steps, ...
    *.png          comparison charts (made by charts.py)

Teammates: to add the BFS and A* agents, put them in search_agents.py
as classes BFSAgent and AStarAgent with a get_action(game) method.
They are picked up automatically.
"""

import argparse
import csv
import os
import random
import time

from logic_agent import LogicAgent
from snake_game import Action, SnakeGame


class RandomAgent:
    """Baseline: picks a random move every turn."""
    name = "Random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    # Pick a random relative move.
    def get_action(self, game):
        return self.rng.choice([Action.STRAIGHT, Action.RIGHT, Action.LEFT])


# Build the list of agents to compare.
def make_agents(qtable_path):
    agents = [RandomAgent(), LogicAgent(use_trap_check=False), LogicAgent(use_trap_check=True)]

    # Q-learning agent, if it has been trained.
    if os.path.exists(qtable_path):
        from q_agent import QLearningAgent
        agents.append(QLearningAgent.load(qtable_path, seed=0))
    else:
        print("No Q-table at", qtable_path, "- run train_q.py first. Skipping Q-learning.")

    # BFS and A* agents, once a teammate adds search_agents.py.
    try:
        import search_agents
        if hasattr(search_agents, "BFSAgent"):
            agents.append(search_agents.BFSAgent())
        if hasattr(search_agents, "AStarAgent"):
            agents.append(search_agents.AStarAgent())
    except ImportError:
        print("No search_agents.py yet - skipping BFS and A*.")
    return agents


# Play one game with one agent. Returns a dict of results.
def play_one_game(agent, seed, width, height):
    game = SnakeGame(width, height, seed=seed)
    start = time.perf_counter()
    while not game.game_over:
        action = agent.get_action(game)
        game.step(action)
    seconds = time.perf_counter() - start
    moves = game.steps
    if moves == 0:
        moves = 1
    return {
        "score": game.score,
        "steps": game.steps,
        "death": game.death_reason,
        "ms_per_move": 1000.0 * seconds / moves,
    }


# Play n_games with every agent and return all rows.
def run_evaluation(agents, n_games, width, height, seed):
    rows = []
    for agent in agents:
        print("Evaluating", agent.name, "...", end=" ", flush=True)
        start = time.time()
        for i in range(n_games):
            result = play_one_game(agent, seed + i, width, height)
            result["agent"] = agent.name
            result["game"] = i + 1
            rows.append(result)
        print("done in", round(time.time() - start, 1), "s")
    return rows


# Turn the per-game rows into one summary row per agent.
def summarize(rows):
    names = []
    for row in rows:
        if row["agent"] not in names:
            names.append(row["agent"])

    summary = []
    for name in names:
        scores = []
        steps = []
        speed = []
        deaths = {}
        for row in rows:
            if row["agent"] == name:
                scores.append(row["score"])
                steps.append(row["steps"])
                speed.append(row["ms_per_move"])
                deaths[row["death"]] = deaths.get(row["death"], 0) + 1
        n = len(scores)
        avg = sum(scores) / n
        # Standard deviation of the score.
        total = 0.0
        for s in scores:
            total += (s - avg) ** 2
        std = (total / n) ** 0.5
        summary.append({
            "agent": name,
            "games": n,
            "avg_score": round(avg, 2),
            "std_score": round(std, 2),
            "best_score": max(scores),
            "worst_score": min(scores),
            "avg_steps": round(sum(steps) / n, 1),
            "ms_per_move": round(sum(speed) / n, 3),
            "died_wall": deaths.get("wall", 0),
            "died_self": deaths.get("self", 0),
            "died_starved": deaths.get("starved", 0),
            "board_full": deaths.get("board_full", 0),
        })
    return summary


# Write a list of dicts to a CSV file.
def write_csv(path, rows, columns):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            out = {}
            for c in columns:
                out[c] = row[c]
            writer.writerow(out)


# Print the summary as a table in the terminal.
def print_table(summary):
    print()
    print("%-20s %8s %6s %10s %10s %8s %6s %8s" % (
        "Agent", "Avg", "Best", "Avg steps", "ms/move", "Wall", "Self", "Starved"))
    print("-" * 82)
    for s in summary:
        print("%-20s %8.2f %6d %10.1f %10.3f %8d %6d %8d" % (
            s["agent"], s["avg_score"], s["best_score"], s["avg_steps"],
            s["ms_per_move"], s["died_wall"], s["died_self"], s["died_starved"]))


def main():
    p = argparse.ArgumentParser(description="Compare all AI Snake agents")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--width", type=int, default=20)
    p.add_argument("--height", type=int, default=20)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--qtable", default="results/q_table.json")
    p.add_argument("--out", default="results/evaluation")
    p.add_argument("--no-charts", action="store_true")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)

    # 1. Run every agent on the same games.
    agents = make_agents(a.qtable)
    rows = run_evaluation(agents, a.games, a.width, a.height, a.seed)
    summary = summarize(rows)

    # 2. Save the results.
    write_csv(os.path.join(a.out, "games.csv"), rows,
              ["agent", "game", "score", "steps", "death", "ms_per_move"])
    write_csv(os.path.join(a.out, "summary.csv"), summary, list(summary[0].keys()))
    print_table(summary)
    print("\nSaved games.csv and summary.csv to", a.out + "/")

    # 3. Make the comparison charts.
    if not a.no_charts:
        from charts import make_all_charts
        make_all_charts(a.out)


if __name__ == "__main__":
    main()
