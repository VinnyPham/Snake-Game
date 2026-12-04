"""
q_agent.py - Tabular Q-learning agent for AI Snake.

Author: Vinny Pham

State : the 11 true/false features from SnakeGame.get_state()
        (2^11 = 2048 possible states, but only a few hundred ever occur).
Action: STRAIGHT / RIGHT / LEFT (relative to the snake's heading).
Update: Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
Policy: epsilon-greedy; epsilon decays after every episode.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from snake_game import Action, SnakeGame

State = Tuple[int, ...]
N_ACTIONS = len(Action)


class QLearningAgent:
    name = "Q-learning"

    def __init__(self,
                 alpha: float = 0.1,          # learning rate
                 gamma: float = 0.9,          # discount factor
                 epsilon: float = 1.0,        # starting exploration rate
                 epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995,  # multiplied in after each episode
                 seed: Optional[int] = None):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(seed)
        self.q: Dict[State, List[float]] = defaultdict(lambda: [0.0] * N_ACTIONS)

    # ------------------------------------------------------------------ #
    # Acting
    # ------------------------------------------------------------------ #
    def choose_action(self, state: State, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return self.rng.randrange(N_ACTIONS)
        return self.best_action(state)

    def best_action(self, state: State) -> int:
        values = self.q[state]
        best = max(values)
        # Random tie-break so an all-zero (unseen) state isn't always STRAIGHT.
        candidates = [a for a, v in enumerate(values) if v == best]
        return self.rng.choice(candidates)

    def get_action(self, game: SnakeGame) -> int:
        """Common agent interface used by play.py and the evaluation scripts.
        Always greedy (no exploration) - this is the trained policy."""
        return self.best_action(game.get_state())

    # ------------------------------------------------------------------ #
    # Learning
    # ------------------------------------------------------------------ #
    def update(self, state: State, action: int, reward: float,
               next_state: State, done: bool) -> float:
        """One Q-learning update. Returns the TD error (useful for debugging)."""
        target = reward if done else reward + self.gamma * max(self.q[next_state])
        td_error = target - self.q[state][action]
        self.q[state][action] += self.alpha * td_error
        return td_error

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        data = {
            "params": {
                "alpha": self.alpha, "gamma": self.gamma,
                "epsilon": self.epsilon, "epsilon_min": self.epsilon_min,
                "epsilon_decay": self.epsilon_decay,
            },
            "q_table": {"".join(map(str, s)): v for s, v in self.q.items()},
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=1)

    @classmethod
    def load(cls, path: str, seed: Optional[int] = None) -> "QLearningAgent":
        with open(path) as f:
            data = json.load(f)
        agent = cls(**data["params"], seed=seed)
        for key, values in data["q_table"].items():
            agent.q[tuple(int(c) for c in key)] = list(values)
        return agent

    def __len__(self) -> int:
        return len(self.q)


def run_episode(game: SnakeGame, agent: QLearningAgent, learn: bool = True) -> Tuple[int, int]:
    """Play one full game. Returns (score, steps survived)."""
    game.reset()
    state = game.get_state()
    while not game.game_over:
        action = agent.choose_action(state, explore=learn)
        reward, done, _ = game.step(action)
        next_state = game.get_state()
        if learn:
            agent.update(state, action, reward, next_state, done)
        state = next_state
    return game.score, game.steps
