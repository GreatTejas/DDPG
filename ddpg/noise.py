"""Action exploration processes."""

from __future__ import annotations

import numpy as np


class GaussianNoise:
    """Independent zero-mean Gaussian noise, reset has no effect."""

    def __init__(self, action_dim: int, std: float, seed: int):
        self.std = std
        self.rng = np.random.default_rng(seed)
        self.action_dim = action_dim

    def sample(self) -> np.ndarray:
        return self.rng.normal(0.0, self.std, size=self.action_dim).astype(np.float32)

    def reset(self) -> None:
        pass


class OrnsteinUhlenbeckNoise:
    """Temporally correlated OU noise, included as an alternative exploration process."""

    def __init__(self, action_dim: int, std: float, seed: int, theta: float = 0.15,
                 dt: float = 0.01, mean: float = 0.0):
        self.std, self.theta, self.dt, self.mean = std, theta, dt, mean
        self.state = np.full(action_dim, mean, dtype=np.float32)
        self.rng = np.random.default_rng(seed)

    def sample(self) -> np.ndarray:
        normal = self.rng.normal(size=self.state.shape).astype(np.float32)
        self.state += self.theta * (self.mean - self.state) * self.dt
        self.state += self.std * np.sqrt(self.dt) * normal
        return self.state.copy()

    def reset(self) -> None:
        self.state.fill(self.mean)
