"""DQN Agent for 2048."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from agents.base import TrainableAgent
from training.networks import build_network


class DQNAgent(TrainableAgent):
    """Deep Q-Network agent with target network, epsilon-greedy, and action masking."""

    def __init__(
        self,
        input_dim: int,
        num_actions: int = 4,
        hidden_dim: int = 256,
        gamma: float = 0.99,
        lr: float = 1e-4,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 100_000,
        use_action_mask: bool = True,
        network_type: str = "mlp",
        device: str = "cpu",
        seed: int | None = None,
    ) -> None:
        self.input_dim = input_dim
        self.num_actions = num_actions
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.use_action_mask = use_action_mask
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.global_step = 0

        # Networks
        self.q_net = build_network(network_type, input_dim, hidden_dim, num_actions).to(device)
        self.target_net = build_network(network_type, input_dim, hidden_dim, num_actions).to(device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

    # ------------------------------------------------------------------
    # Epsilon
    # ------------------------------------------------------------------

    def get_epsilon(self) -> float:
        frac = min(1.0, self.global_step / self.epsilon_decay_steps)
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    # ------------------------------------------------------------------
    # Observation → tensor
    # ------------------------------------------------------------------

    def _obs_to_tensor(self, obs: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if x.dim() == 2:
            # log2 or raw: (size, size) → (1, size*size)
            x = x.unsqueeze(0)
        elif x.dim() == 3:
            # onehot: (size, size, channels) → (1, size*size*channels)
            x = x.unsqueeze(0)
        return x.view(x.shape[0], -1)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(
        self,
        obs: np.ndarray,
        info: dict | None = None,
        training: bool = False,
    ) -> int:
        valid_actions = None
        if self.use_action_mask and info is not None:
            valid_actions = info.get("valid_actions", None)
        if valid_actions is None or len(valid_actions) == 0:
            valid_actions = list(range(self.num_actions))

        epsilon = self.get_epsilon() if training else 0.0

        if training and self.rng.random() < epsilon:
            return int(self.rng.choice(valid_actions))

        with torch.no_grad():
            x = self._obs_to_tensor(obs)
            q_values = self.q_net(x)[0]  # (num_actions,)

            if self.use_action_mask:
                masked_q = torch.full_like(q_values, -1e9)
                masked_q[valid_actions] = q_values[valid_actions]
                action = int(torch.argmax(masked_q).item())
            else:
                action = int(torch.argmax(q_values).item())

        return action

    # ------------------------------------------------------------------
    # Batched action selection (for VecEnv)
    # ------------------------------------------------------------------

    def select_actions(
        self,
        batch_obs: np.ndarray,
        batch_infos: list[dict],
        training: bool = False,
    ) -> list[int]:
        """Select one action per observation in a batch (one forward pass).

        ``batch_obs`` has shape ``(num_envs, *obs_shape)``.
        ``batch_infos[i]`` may contain ``"valid_actions"``.
        """
        num_envs = batch_obs.shape[0]
        epsilon = self.get_epsilon() if training else 0.0

        # Single forward pass for all envs — flatten all trailing dims
        with torch.no_grad():
            x = torch.as_tensor(batch_obs, dtype=torch.float32, device=self.device)
            x = x.view(num_envs, -1)
            q_values = self.q_net(x)  # (num_envs, num_actions)

        actions: list[int] = []
        for i in range(num_envs):
            valid_actions = None
            if self.use_action_mask and batch_infos[i] is not None:
                valid_actions = batch_infos[i].get("valid_actions", None)
            if valid_actions is None or len(valid_actions) == 0:
                valid_actions = list(range(self.num_actions))

            if training and self.rng.random() < epsilon:
                actions.append(int(self.rng.choice(valid_actions)))
                continue

            q_i = q_values[i]
            if self.use_action_mask:
                masked_q = torch.full_like(q_i, -1e9)
                masked_q[valid_actions] = q_i[valid_actions]
                actions.append(int(torch.argmax(masked_q).item()))
            else:
                actions.append(int(torch.argmax(q_i).item()))

        return actions

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def train_step(self, batch: dict) -> float:
        states = torch.as_tensor(batch["states"], dtype=torch.float32, device=self.device)
        states = states.view(states.shape[0], -1)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(batch["next_states"], dtype=torch.float32, device=self.device)
        next_states = next_states.view(next_states.shape[0], -1)

        # Current Q values
        q_values = self.q_net(states)
        q_pred = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q values
        with torch.no_grad():
            next_q_values = self.target_net(next_states)

            if self.use_action_mask:
                for i, valid_acts in enumerate(batch["valid_next_actions"]):
                    if len(valid_acts) > 0:
                        mask = torch.full_like(next_q_values[i], -1e9)
                        mask[valid_acts] = next_q_values[i, valid_acts]
                        next_q_values[i] = mask
                    else:
                        next_q_values[i] = 0.0

            max_next_q = next_q_values.max(dim=1).values
            target = rewards + self.gamma * (1.0 - dones) * max_next_q

        loss = self.loss_fn(q_pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.global_step += 1
        return float(loss.item())

    # ------------------------------------------------------------------
    # Target network
    # ------------------------------------------------------------------

    def update_target_network(self) -> None:
        self.target_net.load_state_dict(self.q_net.state_dict())

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        torch.save({
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
        }, path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(checkpoint["q_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.global_step = checkpoint.get("global_step", 0)
