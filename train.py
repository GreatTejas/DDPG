"""Train a from-scratch DDPG agent on Gymnasium Pendulum-v1."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from ddpg import DDPGAgent
from ddpg.noise import GaussianNoise, OrnsteinUhlenbeckNoise
from ddpg.utils import get_device, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-id", default="Pendulum-v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-steps", type=int, default=50_000)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--actor-lr", type=float, default=1e-3)
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--noise", choices=["gaussian", "ou"], default="gaussian")
    parser.add_argument("--noise-std", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--update-after", type=int, default=1_000)
    parser.add_argument("--update-every", type=int, default=1)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--plot-window", type=int, default=20)
    return parser.parse_args()


def save_plot(episodes: list[dict], output: Path, window: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    returns = np.array([row["return"] for row in episodes], dtype=np.float32)
    plt.figure(figsize=(9, 5))
    plt.plot(np.arange(1, len(returns) + 1), returns, alpha=0.35, label="Episode return")
    if len(returns):
        average = np.convolve(returns, np.ones(min(window, len(returns))) / min(window, len(returns)), mode="valid")
        plt.plot(np.arange(min(window, len(returns)), len(returns) + 1), average, label=f"Moving average ({window})")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title("DDPG on Pendulum-v1")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = get_device()
    print(f"Seed: {args.seed} | Device: {device}")
    env = gym.make(args.env_id)
    observation, _ = env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    observation_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    action_limit = float(np.asarray(env.action_space.high).reshape(-1)[0])
    agent = DDPGAgent(observation_dim, action_dim, action_limit, tuple(args.hidden_sizes),
                      args.actor_lr, args.critic_lr, args.gamma, args.tau, args.buffer_size,
                      args.batch_size, args.seed, device)
    noise = (GaussianNoise(action_dim, args.noise_std, args.seed + 1) if args.noise == "gaussian"
             else OrnsteinUhlenbeckNoise(action_dim, args.noise_std, args.seed + 1))
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.results_dir / "episode_returns.csv"
    episodes: list[dict] = []
    episode_return, episode_length, episode_index = 0.0, 0, 0
    best_return = -float("inf")

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["episode", "return", "length", "steps"])
        writer.writeheader()
        for step in range(1, args.total_steps + 1):
            if step <= args.warmup_steps:
                action = env.action_space.sample()
            else:
                action = agent.act(observation)
                action = np.clip(action + noise.sample(), env.action_space.low, env.action_space.high)
            next_observation, reward, terminated, truncated, _ = env.step(action)
            # Time-limit truncation ends the collected episode, but is not a terminal MDP state.
            agent.store(observation, action, float(reward), next_observation, terminated)
            observation = next_observation
            episode_return += float(reward)
            episode_length += 1

            if step >= args.update_after and step % args.update_every == 0 and len(agent.replay_buffer) >= args.batch_size:
                agent.update()

            if terminated or truncated:
                episode_index += 1
                row = {"episode": episode_index, "return": episode_return,
                       "length": episode_length, "steps": step}
                episodes.append(row)
                writer.writerow(row)
                csv_file.flush()
                print(f"Episode {episode_index:4d} | steps {step:6d} | return {episode_return:8.2f}")
                if episode_return > best_return:
                    best_return = episode_return
                    agent.save(args.checkpoint_dir / "best.pt", args.seed, vars(args))
                observation, _ = env.reset()
                noise.reset()
                episode_return, episode_length = 0.0, 0

    agent.save(args.checkpoint_dir / "final.pt", args.seed, vars(args))
    with (args.results_dir / "episode_returns.json").open("w", encoding="utf-8") as file:
        json.dump(episodes, file, indent=2)
    save_plot(episodes, args.results_dir / "learning_curve.png", args.plot_window)
    print(f"Saved {len(episodes)} episodes; final training return: {episodes[-1]['return']:.2f}" if episodes else "No complete episode recorded.")
    print(f"CSV: {csv_path} | Plot: {args.results_dir / 'learning_curve.png'}")
    env.close()


if __name__ == "__main__":
    main()
