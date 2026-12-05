"""Actor and critic multilayer perceptrons used by DDPG."""

from __future__ import annotations

import torch
from torch import nn


def _mlp(sizes: list[int], activation: type[nn.Module] = nn.ReLU) -> nn.Sequential:
    layers: list[nn.Module] = []
    for index, (input_size, output_size) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(input_size, output_size))
        if index < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Deterministic policy with tanh output scaled to environment bounds."""

    def __init__(self, observation_dim: int, action_dim: int, hidden_sizes: tuple[int, ...], action_limit: float):
        super().__init__()
        self.network = _mlp([observation_dim, *hidden_sizes, action_dim])
        self.register_buffer("action_limit", torch.tensor(action_limit, dtype=torch.float32))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.action_limit * torch.tanh(self.network(observations))


class Critic(nn.Module):
    """Q(s, a) network that concatenates state and continuous action."""

    def __init__(self, observation_dim: int, action_dim: int, hidden_sizes: tuple[int, ...]):
        super().__init__()
        self.network = _mlp([observation_dim + action_dim, *hidden_sizes, 1])

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat((observations, actions), dim=-1)).squeeze(-1)
