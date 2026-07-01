"""Vectorized 2048 environment — runs N envs in parallel for faster data collection."""

from __future__ import annotations

import numpy as np

from game2048.env import Game2048Env


class SyncVecEnv:
    """Synchronous vectorized environment.

    Steps *num_envs* independent ``Game2048Env`` instances each call.
    Environments auto-reset when they terminate or truncate, so the caller
    always sees ``num_envs`` active sub-environments.

    Observation shape is ``(num_envs, *single_obs_shape)``.
    """

    def __init__(
        self,
        num_envs: int = 4,
        size: int = 4,
        seed: int | None = None,
        obs_mode: str = "log2",
        max_tile_power: int = 15,
        invalid_move_penalty: float = -1.0,
        max_steps: int | None = None,
    ) -> None:
        self.num_envs = num_envs
        self.envs: list[Game2048Env] = []
        base_seed = seed if seed is not None else 0

        for i in range(num_envs):
            env = Game2048Env(
                size=size,
                seed=base_seed + i,
                obs_mode=obs_mode,
                max_tile_power=max_tile_power,
                invalid_move_penalty=invalid_move_penalty,
                max_steps=max_steps,
            )
            self.envs.append(env)

        # Per-episode stats
        self._episode_returns = np.zeros(num_envs, dtype=np.float64)
        self._episode_lengths = np.zeros(num_envs, dtype=np.int64)
        self._episode_max_tiles = np.zeros(num_envs, dtype=np.int32)

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------

    def reset(self) -> tuple[np.ndarray, list[dict]]:
        """Reset all envs. Returns (batched_obs, list_of_info)."""
        obs_list: list[np.ndarray] = []
        info_list: list[dict] = []
        for env in self.envs:
            obs, info = env.reset()
            obs_list.append(obs)
            info_list.append(info)
        self._episode_returns[:] = 0
        self._episode_lengths[:] = 0
        self._episode_max_tiles[:] = 0
        return np.stack(obs_list), info_list

    def step(self, actions: list[int] | np.ndarray) -> tuple[
        np.ndarray,      # batched obs        (num_envs, ...)
        np.ndarray,      # batched rewards    (num_envs,)
        np.ndarray,      # batched terminated (num_envs,)
        np.ndarray,      # batched truncated  (num_envs,)
        list[dict],      # list of info
        list[dict],      # list of episode-end stats (empty dict if not done)
    ]:
        """Step all envs with one action per env.

        Returns ``(obs, rewards, terminated, truncated, infos, episode_stats)``.
        ``episode_stats[i]`` is non-empty when env *i* just finished an episode
        and contains ``{"score": ..., "max_tile": ..., "length": ...}``.
        The terminated env is automatically reset before returning.
        """
        assert len(actions) == self.num_envs

        obs_list: list[np.ndarray] = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminateds = np.zeros(self.num_envs, dtype=bool)
        truncateds = np.zeros(self.num_envs, dtype=bool)
        info_list: list[dict] = []
        episode_stats: list[dict] = [{} for _ in range(self.num_envs)]

        for i, (env, action) in enumerate(zip(self.envs, actions)):
            obs, reward, terminated, truncated, info = env.step(int(action))
            rewards[i] = reward
            terminateds[i] = terminated
            truncateds[i] = truncated
            self._episode_returns[i] += reward
            self._episode_lengths[i] += 1
            self._episode_max_tiles[i] = max(self._episode_max_tiles[i], info["max_tile"])

            done = terminated or truncated
            # Save the step info BEFORE auto-reset (so "moved" etc. are preserved)
            step_info = dict(info)
            if done:
                episode_stats[i] = {
                    "score": info["score"],
                    "max_tile": info["max_tile"],
                    "length": int(self._episode_lengths[i]),
                    "episode_return": float(self._episode_returns[i]),
                }
                # Auto-reset — obs is fresh, but info stays from the terminal step
                obs, _ = env.reset()
                self._episode_returns[i] = 0
                self._episode_lengths[i] = 0
                self._episode_max_tiles[i] = 0

            obs_list.append(obs)
            info_list.append(step_info)

        return (
            np.stack(obs_list),
            rewards,
            terminateds,
            truncateds,
            info_list,
            episode_stats,
        )

    def get_valid_actions(self) -> list[list[int]]:
        """Return valid actions for every env (does not mutate state)."""
        return [env.get_valid_actions() for env in self.envs]

    def render(self, env_idx: int = 0) -> str:
        return self.envs[env_idx].render()

    @property
    def obs_mode(self) -> str:
        return self.envs[0].obs_mode

    @property
    def max_tile_power(self) -> int:
        return self.envs[0].max_tile_power

    def close(self) -> None:
        pass  # No resources to release for sync envs
