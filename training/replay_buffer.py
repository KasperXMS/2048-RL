"""Replay buffer for DQN training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    valid_next_actions: list[int]


class ReplayBuffer:
    """Fixed-size circular replay buffer."""

    def __init__(self, capacity: int, seed: int | None = None) -> None:
        self.capacity = capacity
        self.buffer: list[Transition] = []
        self.position = 0
        self.rng = np.random.default_rng(seed)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        valid_next_actions: list[int],
    ) -> None:
        transition = Transition(
            state=np.array(state, copy=True),
            action=int(action),
            reward=float(reward),
            next_state=np.array(next_state, copy=True),
            done=bool(done),
            valid_next_actions=list(valid_next_actions),
        )
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> dict:
        indices = self.rng.choice(len(self.buffer), size=batch_size, replace=False)
        samples = [self.buffer[i] for i in indices]
        return {
            "states": np.stack([t.state for t in samples]),
            "actions": np.array([t.action for t in samples], dtype=np.int64),
            "rewards": np.array([t.reward for t in samples], dtype=np.float32),
            "next_states": np.stack([t.next_state for t in samples]),
            "dones": np.array([t.done for t in samples], dtype=np.float32),
            "valid_next_actions": [t.valid_next_actions for t in samples],
        }

    def __len__(self) -> int:
        return len(self.buffer)
