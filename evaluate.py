"""Evaluate a saved DDPG checkpoint on Pendulum-v1."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from ddpg import DDPGAgent
from ddpg.utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/final.pt"))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render", action="store_true", help="Open a live human-rendered window")
    parser.add_argument("--save-video", action="store_true", help="Save an MP4 rollout under results/videos")
    parser.add_argument("--video-length", type=int, default=1, help="Number of initial episodes to record")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--env-id", default="Pendulum-v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes < 1:
        raise SystemExit("--episodes must be at least 1.")
    if args.video_length < 1:
        raise SystemExit("--video-length must be at least 1.")
    if args.render and args.save_video:
        raise SystemExit("Choose either --render or --save-video; Gymnasium uses one render mode per environment.")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}. Run train.py first.")
    device = get_device()
    print(f"Device: {device}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    render_mode = "human" if args.render else ("rgb_array" if args.save_video else None)
    env = gym.make(args.env_id, render_mode=render_mode)
    if args.save_video:
        video_dir = args.results_dir / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        env = gym.wrappers.RecordVideo(env, video_folder=str(video_dir),
                                       episode_trigger=lambda episode: episode < args.video_length,
                                       name_prefix="ddpg-pendulum")
    observation_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    agent = DDPGAgent(observation_dim, action_dim, float(np.asarray(env.action_space.high).reshape(-1)[0]),
                      tuple(checkpoint["hidden_sizes"]), gamma=checkpoint["gamma"], tau=checkpoint["tau"],
                      batch_size=checkpoint["batch_size"], device=device)
    agent.load(args.checkpoint)
    returns: list[float] = []
    for episode in range(args.episodes):
        observation, _ = env.reset(seed=args.seed + episode)
        total_return = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action = agent.act(observation)  # Evaluation uses the policy without exploration noise.
            observation, reward, terminated, truncated, _ = env.step(action)
            total_return += float(reward)
        returns.append(total_return)
        print(f"Evaluation episode {episode + 1:2d}: return {total_return:.2f}")
    print(f"Mean return: {np.mean(returns):.2f} | Std return: {np.std(returns):.2f}")
    if args.save_video:
        print(f"Video saved under {args.results_dir / 'videos'}")
    env.close()


if __name__ == "__main__":
    main()
