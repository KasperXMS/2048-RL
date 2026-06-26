"""Neural network architectures for DQN."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPDQN(nn.Module):
    """Simple 3-layer MLP for DQN."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_actions: int = 4,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DuelingDQN(nn.Module):
    """Dueling DQN — separate value and advantage streams.

    Q(s,a) = V(s) + A(s,a) - mean(A(s,·))
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_actions: int = 4,
    ) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared = self.shared(x)
        value = self.value_stream(shared)           # (batch, 1)
        advantage = self.advantage_stream(shared)    # (batch, num_actions)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


def build_network(
    network_type: str,
    input_dim: int,
    hidden_dim: int = 256,
    num_actions: int = 4,
) -> nn.Module:
    """Factory for DQN network variants."""
    if network_type == "mlp":
        return MLPDQN(input_dim, hidden_dim, num_actions)
    elif network_type == "dueling":
        return DuelingDQN(input_dim, hidden_dim, num_actions)
    else:
        raise ValueError(f"Unknown network_type: {network_type}")
