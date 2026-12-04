"""
train_q.py - Train the Q-learning agent and plot its learning curve.

Author: Vinny Pham

Usage:
    python train_q.py                       # 3000 episodes, default params
    python train_q.py --episodes 5000 --alpha 0.1 --gamma 0.9
    python train_q.py --render-every 500    # watch a game every 500 episodes (Pygame)

Outputs (in results/):
    q_table.json              trained Q-table (load with QLearningAgent.load)
    training_log.csv          episode, score, steps, epsilon, states_seen
    learning_curve.png        score per episode + moving average
"""

from __future__ import annotations

import argparse
import csv
import os
import time

from q_agent import QLearningAgent, run_episode
from snake_game import SnakeGame


def moving_average(values, window):
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def plot_learning_curve(scores, epsilons, path, window=100, title="Q-learning"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episodes = range(1, len(scores) + 1)
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(episodes, scores, color="#b8c4d6", linewidth=0.6, label="Score per game")
    ax1.plot(episodes, moving_average(scores, window), color="#1f5fbf",
             linewidth=2, label=f"{window}-game moving average")
    ax1.set_xlabel("Episode (game)")
    ax1.set_ylabel("Score (food eaten)")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(episodes, epsilons, color="#d9822b", linestyle="--",
             linewidth=1.2, label="Epsilon (exploration)")
    ax2.set_ylabel("Epsilon")
    ax2.set_ylim(0, 1.05)

    lines = ax1.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax1.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="upper left")
    ax1.set_title(f"{title} learning curve")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(episodes=3000, alpha=0.1, gamma=0.9, epsilon_decay=0.995,
          epsilon_min=0.01, width=20, height=20, seed=0,
          out_dir="results", render_every=0, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    game = SnakeGame(width, height, seed=seed)
    agent = QLearningAgent(alpha=alpha, gamma=gamma,
                           epsilon_decay=epsilon_decay,
                           epsilon_min=epsilon_min, seed=seed)

    scores, steps_list, epsilons, states = [], [], [], []
    best = 0
    t0 = time.time()
    for ep in range(1, episodes + 1):
        score, steps = run_episode(game, agent, learn=True)
        scores.append(score)
        steps_list.append(steps)
        epsilons.append(agent.epsilon)
        states.append(len(agent))
        best = max(best, score)
        agent.decay_epsilon()

        if verbose and (ep % 100 == 0 or ep == episodes):
            recent = scores[-100:]
            print(f"Ep {ep:5d} | avg(100) {sum(recent)/len(recent):5.2f} | "
                  f"best {best:3d} | eps {agent.epsilon:.3f} | "
                  f"states {len(agent):4d} | {time.time()-t0:5.1f}s")

        if render_every and ep % render_every == 0:
            from display import watch   # imported lazily: Pygame optional
            watch(SnakeGame(width, height), agent.get_action,
                  n_games=1, fps=30, label=f"Q-learning ep {ep}")

    agent.save(os.path.join(out_dir, "q_table.json"))
    with open(os.path.join(out_dir, "training_log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "score", "steps", "epsilon", "states_seen"])
        for i in range(episodes):
            w.writerow([i + 1, scores[i], steps_list[i],
                        round(epsilons[i], 5), states[i]])
    plot_learning_curve(scores, epsilons,
                        os.path.join(out_dir, "learning_curve.png"))
    if verbose:
        print(f"\nSaved Q-table, log and learning curve to {out_dir}/")
    return agent, scores


def evaluate(agent, n_games=100, width=20, height=20, seed=123):
    """Greedy play, no learning. Returns (avg score, max score, avg steps)."""
    game = SnakeGame(width, height, seed=seed)
    scores, steps = [], []
    for _ in range(n_games):
        s, st = run_episode(game, agent, learn=False)
        scores.append(s)
        steps.append(st)
    return sum(scores) / n_games, max(scores), sum(steps) / n_games


def main():
    p = argparse.ArgumentParser(description="Train the Q-learning Snake agent")
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--epsilon-decay", type=float, default=0.995)
    p.add_argument("--epsilon-min", type=float, default=0.01)
    p.add_argument("--width", type=int, default=20)
    p.add_argument("--height", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--render-every", type=int, default=0,
                   help="Watch one game in Pygame every N episodes (0 = never)")
    a = p.parse_args()

    agent, _ = train(a.episodes, a.alpha, a.gamma, a.epsilon_decay,
                     a.epsilon_min, a.width, a.height, a.seed, a.out,
                     a.render_every)
    avg, best, avg_steps = evaluate(agent, 100, a.width, a.height)
    print(f"Evaluation (100 greedy games): avg score {avg:.2f}, "
          f"best {best}, avg steps {avg_steps:.0f}")


if __name__ == "__main__":
    main()
