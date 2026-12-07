"""
play.py - Watch an agent play AI Snake in a Pygame window.

Author: Vinny Pham

Usage:
    python play.py human                      # play yourself (arrow keys)
    python play.py q                          # trained Q-learning agent
    python play.py q --qtable results/q_table.json --games 10 --fps 20
    python play.py random                     # random baseline
    python play.py logic                      # logic agent with trap check
    python play.py logic-basic                # logic agent without trap check

Teammates: to add your agent here, give it a get_action(game) method that
returns Action.STRAIGHT / RIGHT / LEFT and add it to AGENTS below.
"""

from __future__ import annotations

import argparse
import os
import random

from snake_game import Action, SnakeGame
from agents.search_agent import BFSAgent, AStarAgent
from logic_agent import LogicAgent

class RandomAgent:
    name = "Random"

    def get_action(self, game: SnakeGame) -> int:
        return random.choice(list(Action))


def load_q_agent(path):
    from q_agent import QLearningAgent
    if not os.path.exists(path):
        raise SystemExit(f"No Q-table at {path}. Run `python train_q.py` first.")
    return QLearningAgent.load(path)


def main():
    p = argparse.ArgumentParser(description="Watch an AI Snake agent play")
    p.add_argument("agent", choices=["human", "q", "random", "bfs", "astar", "logic", "logic-basic"])
    p.add_argument("--qtable", default="results/q_table.json")
    p.add_argument("--games", type=int, default=5)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--width", type=int, default=20)
    p.add_argument("--height", type=int, default=20)
    a = p.parse_args()

    from display import play_human, watch

    if a.agent == "human":
        play_human(a.width, a.height)
        return
    if a.agent == "q":
        agent = load_q_agent(a.qtable)
    elif a.agent == "bfs":
        agent = BFSAgent()
    elif a.agent == "astar":
        agent = AStarAgent()
    elif a.agent == "logic":
        agent = LogicAgent(use_trap_check=True)
    elif a.agent == "logic-basic":
        agent = LogicAgent(use_trap_check=False)
    else:
        agent = RandomAgent()

    game = SnakeGame(a.width, a.height)
    scores = watch(game, agent.get_action, a.games, a.fps, label=agent.name)
    if scores:
        print(f"Average score over {len(scores)} games: "
              f"{sum(scores)/len(scores):.2f}")


if __name__ == "__main__":
    main()
