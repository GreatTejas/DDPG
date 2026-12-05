"""Regenerate the episode return plot from the training CSV log."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/episode_returns.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/learning_curve.png"))
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Return log not found: {args.input}. Run train.py first.")
    with args.input.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise SystemExit("The CSV contains no complete episode returns yet.")
    episodes = np.array([int(row["episode"]) for row in rows])
    returns = np.array([float(row["return"]) for row in rows])
    window = max(1, min(args.window, len(returns)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    plt.plot(episodes, returns, alpha=0.35, label="Episode return")
    moving_average = np.convolve(returns, np.ones(window) / window, mode="valid")
    plt.plot(episodes[window - 1:], moving_average, label=f"Moving average ({window})")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title("DDPG on Pendulum-v1")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output, dpi=160)
    plt.close()
    print(f"Saved plot to {args.output}")


if __name__ == "__main__":
    main()
