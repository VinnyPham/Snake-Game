"""
tune_q.py - Hyperparameter tuning for the Q-learning agent.

Author: Vinny Pham

Grid-searches alpha (learning rate), gamma (discount) and epsilon decay.
Each setting is trained with several seeds, then evaluated with greedy play
(no exploration) so settings are compared fairly.

Usage:
    python tune_q.py                    # default grid, 1500 episodes, 3 seeds
    python tune_q.py --episodes 3000 --seeds 5

Outputs (in results/tuning/):
    tuning_results.csv        one row per setting, sorted best first
    tuning_curves.png         moving-average learning curves of the top settings
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import statistics

from train_q import evaluate, moving_average, train

DEFAULT_GRID = {
    "alpha": [0.05, 0.1, 0.3],
    "gamma": [0.8, 0.9, 0.95],
    "epsilon_decay": [0.99, 0.995, 0.998],
}


def plot_top_curves(curves, path, top=5, window=100):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    for label, scores in curves[:top]:
        ax.plot(moving_average(scores, window), linewidth=1.8, label=label)
    ax.set_xlabel("Episode (game)")
    ax.set_ylabel(f"Score ({window}-game moving average)")
    ax.set_title(f"Q-learning tuning: top {min(top, len(curves))} settings")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Tune Q-learning hyperparameters")
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--eval-games", type=int, default=50)
    p.add_argument("--out", default="results/tuning")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    keys = list(DEFAULT_GRID)
    combos = list(itertools.product(*DEFAULT_GRID.values()))
    rows, curves = [], []
    for i, values in enumerate(combos, 1):
        params = dict(zip(keys, values))
        evals, seed_curves = [], []
        for seed in range(a.seeds):
            agent, scores = train(episodes=a.episodes, seed=seed,
                                  out_dir=os.path.join(a.out, "tmp"),
                                  verbose=False, **params)
            avg, _, _ = evaluate(agent, a.eval_games, seed=1000 + seed)
            evals.append(avg)
            seed_curves.append(scores)
        mean_curve = [statistics.mean(x) for x in zip(*seed_curves)]
        mean_eval = statistics.mean(evals)
        std_eval = statistics.pstdev(evals)
        rows.append({**params, "eval_avg_score": round(mean_eval, 3),
                     "eval_std": round(std_eval, 3)})
        label = (f"a={params['alpha']} g={params['gamma']} "
                 f"decay={params['epsilon_decay']}")
        curves.append((label, mean_curve, mean_eval))
        print(f"[{i:2d}/{len(combos)}] {label:32s} -> "
              f"eval avg {mean_eval:5.2f} +/- {std_eval:.2f}")

    rows.sort(key=lambda r: r["eval_avg_score"], reverse=True)
    curves.sort(key=lambda c: c[2], reverse=True)

    with open(os.path.join(a.out, "tuning_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot_top_curves([(lbl, sc) for lbl, sc, _ in curves],
                    os.path.join(a.out, "tuning_curves.png"))

    best = rows[0]
    print("\nBest setting:", {k: best[k] for k in keys},
          f"-> eval avg {best['eval_avg_score']}")
    print(f"Train it fully with:\n  python train_q.py --alpha {best['alpha']} "
          f"--gamma {best['gamma']} --epsilon-decay {best['epsilon_decay']}")


if __name__ == "__main__":
    main()
