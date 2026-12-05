"""Uniform replay buffer storing transitions as NumPy arrays."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class ReplayBatch(NamedTuple):
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    dones: np.ndarray


class ReplayBuffer:
    """Fixed-capacity FIFO buffer with uniform minibatch sampling."""

    def __init__(self, capacity: int, observation_dim: int, action_dim: int, seed: int):
        self.capacity = capacity
        self.observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, observation: np.ndarray, action: np.ndarray, reward: float,
            next_observation: np.ndarray, done: bool) -> None:
        """Store one (s, a, r, s', done) transition."""
        self.observations[self.position] = observation
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_observations[self.position] = next_observation
        self.dones[self.position] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> ReplayBatch:
        """Sample a uniform minibatch without replacement."""
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return ReplayBatch(self.observations[indices], self.actions[indices],
                           self.rewards[indices], self.next_observations[indices], self.dones[indices])

    def __len__(self) -> int:
        """Return the number of transitions currently stored."""
        return self.size
