"""DDPG agent: action selection, gradient updates, target updates, and checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ddpg.networks import Actor, Critic
from ddpg.replay_buffer import ReplayBuffer


class DDPGAgent:
    """Deep Deterministic Policy Gradient with replay and target networks."""

    def __init__(self, observation_dim: int, action_dim: int, action_limit: float,
                 hidden_sizes: tuple[int, ...] = (256, 256), actor_lr: float = 1e-3,
                 critic_lr: float = 1e-3, gamma: float = 0.99, tau: float = 0.005,
                 buffer_size: int = 1_000_000, batch_size: int = 256, seed: int = 42,
                 device: torch.device | None = None):
        self.device = device or torch.device("cpu")
        self.gamma, self.tau, self.batch_size = gamma, tau, batch_size
        self.actor = Actor(observation_dim, action_dim, hidden_sizes, action_limit).to(self.device)
        self.critic = Critic(observation_dim, action_dim, hidden_sizes).to(self.device)
        self.actor_target = Actor(observation_dim, action_dim, hidden_sizes, action_limit).to(self.device)
        self.critic_target = Critic(observation_dim, action_dim, hidden_sizes).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.replay_buffer = ReplayBuffer(buffer_size, observation_dim, action_dim, seed)

    def act(self, observation: np.ndarray) -> np.ndarray:
        """Return the deterministic policy action without exploration noise."""
        state = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return self.actor(state).squeeze(0).cpu().numpy()

    def store(self, observation: np.ndarray, action: np.ndarray, reward: float,
              next_observation: np.ndarray, done: bool) -> None:
        self.replay_buffer.add(observation, action, reward, next_observation, done)

    def update(self) -> dict[str, float]:
        """Run one critic update, actor update, and pair of soft target updates."""
        batch = self.replay_buffer.sample(self.batch_size)
        states = torch.as_tensor(batch.observations, device=self.device)
        actions = torch.as_tensor(batch.actions, device=self.device)
        rewards = torch.as_tensor(batch.rewards, device=self.device)
        next_states = torch.as_tensor(batch.next_observations, device=self.device)
        dones = torch.as_tensor(batch.dones, device=self.device)

        with torch.no_grad():
            # Eq. 1: Critic target y = r + gamma * (1 - done) * Q_target(s', mu_target(s')).
            target_actions = self.actor_target(next_states)
            targets = rewards + self.gamma * (1.0 - dones) * self.critic_target(next_states, target_actions)

        # Eq. 2: Critic loss is minibatch mean squared error between Q(s, a) and y.
        predicted_q = self.critic(states, actions)
        critic_loss = nn.functional.mse_loss(predicted_q, targets)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        # Eq. 3: Deterministic policy gradient; minimize -Q(s, mu(s)) to maximize Q.
        actor_loss = -self.critic(states, self.actor(states)).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        # Eq. 4: Polyak averaging, theta_target <- tau * theta + (1 - tau) * theta_target.
        self.soft_update(self.actor, self.actor_target, self.tau)
        self.soft_update(self.critic, self.critic_target, self.tau)
        return {"critic_loss": float(critic_loss.detach().cpu()), "actor_loss": float(actor_loss.detach().cpu())}

    @staticmethod
    @torch.no_grad()
    def soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
        """Apply one Polyak averaging update to all parameters and buffers."""
        # Eq. 4: theta_target <- tau * theta + (1 - tau) * theta_target.
        for target_parameter, source_parameter in zip(target.parameters(), source.parameters()):
            target_parameter.mul_(1.0 - tau).add_(source_parameter, alpha=tau)
        for target_buffer, source_buffer in zip(target.buffers(), source.buffers()):
            target_buffer.copy_(source_buffer)

    def save(self, path: str | Path, seed: int = 42, config: dict[str, Any] | None = None) -> None:
        """Save online network weights and reconstruction metadata."""
        checkpoint = {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                      "actor_target": self.actor_target.state_dict(), "critic_target": self.critic_target.state_dict(),
                      "observation_dim": self.actor.network[0].in_features,
                      "action_dim": self.actor.network[-1].out_features,
                      "action_limit": float(self.actor.action_limit.item()),
                      "hidden_sizes": [layer.out_features for layer in self.actor.network if isinstance(layer, nn.Linear)][:-1],
                      "gamma": self.gamma, "tau": self.tau, "batch_size": self.batch_size,
                      "seed": seed, "config": config or {}}
        torch.save(checkpoint, path)

    def load(self, path: str | Path) -> None:
        """Load actor and critic weights from a checkpoint onto the selected device."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_target.load_state_dict(checkpoint["actor_target"])
        self.critic_target.load_state_dict(checkpoint["critic_target"])
