"""DQN training loop."""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict

import numpy as np

from game2048.env import Game2048Env
from training.config import resolve_device
from training.replay_buffer import ReplayBuffer
from training.utils import compute_input_dim, transform_reward


class DQNTrainer:
    """Manages the full DQN training lifecycle."""

    def __init__(self, config: dict) -> None:
        # Lazy import to break circular dependency (agents.dqn_agent → training)
        from agents.dqn_agent import DQNAgent

        self.config = dict(config)
        device = resolve_device(config.get("device", "auto"))
        self.config["device"] = device

        seed = config.get("seed", 42)

        self.env = Game2048Env(
            seed=seed,
            obs_mode=config.get("obs_mode", "onehot"),
            max_tile_power=config.get("max_tile_power", 15),
            invalid_move_penalty=config.get("invalid_move_penalty", -1.0),
            max_steps=config.get("max_steps_per_episode", None),
        )
        self.eval_env = Game2048Env(
            seed=seed,
            obs_mode=config.get("obs_mode", "onehot"),
            max_tile_power=config.get("max_tile_power", 15),
            invalid_move_penalty=config.get("invalid_move_penalty", -1.0),
            max_steps=config.get("max_steps_per_episode", None),
        )

        input_dim = compute_input_dim(
            config.get("obs_mode", "onehot"),
            config.get("max_tile_power", 15),
        )

        self.agent = DQNAgent(
            input_dim=input_dim,
            num_actions=4,
            hidden_dim=config.get("hidden_dim", 256),
            gamma=config.get("gamma", 0.99),
            lr=config.get("lr", 1e-4),
            epsilon_start=config.get("epsilon_start", 1.0),
            epsilon_end=config.get("epsilon_end", 0.05),
            epsilon_decay_steps=config.get("epsilon_decay_steps", 100_000),
            use_action_mask=config.get("use_action_mask", True),
            network_type=config.get("network_type", "mlp"),
            device=device,
            seed=seed,
        )

        self.replay_buffer = ReplayBuffer(
            capacity=config.get("buffer_capacity", 100_000),
            seed=seed,
        )

        self.global_step = 0
        self.best_eval_score = -float("inf")

        # Paths
        self.save_dir = config.get("save_dir", "checkpoints/dqn_v1")
        self.log_dir = config.get("log_dir", "logs/dqn_v1")
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self) -> None:
        max_episodes = self.config.get("max_episodes", 20_000)
        batch_size = self.config.get("batch_size", 128)
        learning_starts = self.config.get("learning_starts", 5_000)
        train_freq = self.config.get("train_freq", 1)
        target_update_interval = self.config.get("target_update_interval", 1_000)
        eval_interval = self.config.get("eval_interval", 100)
        eval_episodes = self.config.get("eval_episodes", 50)

        log_path = os.path.join(self.log_dir, "training_log.csv")
        log_file = open(log_path, "w", newline="")
        fieldnames = [
            "episode", "global_step", "score", "max_tile", "steps",
            "episode_reward", "epsilon", "mean_loss", "invalid_move_rate",
            "eval_avg_score", "eval_best_score", "eval_avg_max_tile", "eval_best_max_tile",
        ]
        log_writer = csv.DictWriter(log_file, fieldnames=fieldnames)
        log_writer.writeheader()

        for episode in range(max_episodes):
            obs, info = self.env.reset()
            done = False
            episode_score = 0
            episode_reward = 0.0
            episode_steps = 0
            invalid_moves = 0
            losses: list[float] = []

            while not done:
                valid_actions = self.env.get_valid_actions()
                info["valid_actions"] = valid_actions
                action = self.agent.select_action(obs, info, training=True)

                next_obs, raw_reward, terminated, truncated, next_info = self.env.step(action)
                done = terminated or truncated
                next_valid_actions = self.env.get_valid_actions()
                next_info["valid_actions"] = next_valid_actions
                moved = next_info["moved"]

                train_reward = transform_reward(raw_reward, moved, terminated, self.config)
                if not moved:
                    invalid_moves += 1

                self.replay_buffer.add(
                    state=obs,
                    action=action,
                    reward=train_reward,
                    next_state=next_obs,
                    done=done,
                    valid_next_actions=next_valid_actions,
                )

                if (
                    len(self.replay_buffer) >= learning_starts
                    and self.global_step % train_freq == 0
                ):
                    batch = self.replay_buffer.sample(batch_size)
                    loss = self.agent.train_step(batch)
                    losses.append(loss)

                if self.global_step > 0 and self.global_step % target_update_interval == 0:
                    self.agent.update_target_network()

                obs = next_obs
                info = next_info
                episode_reward += train_reward
                episode_steps += 1
                self.global_step += 1

            # Episode logging
            row = {
                "episode": episode,
                "global_step": self.global_step,
                "score": info.get("score", episode_score),
                "max_tile": info.get("max_tile", 0),
                "steps": episode_steps,
                "episode_reward": episode_reward,
                "epsilon": self.agent.get_epsilon(),
                "mean_loss": float(np.mean(losses)) if losses else None,
                "invalid_move_rate": invalid_moves / max(1, episode_steps),
            }

            # Periodic evaluation
            if episode > 0 and episode % eval_interval == 0:
                eval_metrics = self.evaluate(eval_episodes)
                row.update({
                    "eval_avg_score": eval_metrics["avg_score"],
                    "eval_best_score": eval_metrics["best_score"],
                    "eval_avg_max_tile": eval_metrics["avg_max_tile"],
                    "eval_best_max_tile": eval_metrics["best_max_tile"],
                })
                if eval_metrics["avg_score"] > self.best_eval_score:
                    self.best_eval_score = eval_metrics["avg_score"]
                    self.save_checkpoint("best_model.pt", episode)
                    print(f"  [Episode {episode}] New best eval score: {self.best_eval_score:.1f}")

            log_writer.writerow(row)
            log_file.flush()

            # Save latest checkpoint periodically
            if episode > 0 and episode % eval_interval == 0:
                self.save_checkpoint("latest_model.pt", episode)

            if (episode + 1) % max(1, max_episodes // 20) == 0:
                print(
                    f"Episode {episode + 1}/{max_episodes} | "
                    f"Score: {row['score']} | "
                    f"Max tile: {row['max_tile']} | "
                    f"Steps: {episode_steps} | "
                    f"Eps: {row['epsilon']:.3f}"
                )

        # Final save
        self.save_checkpoint("latest_model.pt", max_episodes - 1)
        log_file.close()
        print(f"Training complete. Logs saved to {log_path}")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, num_episodes: int) -> dict:
        scores: list[int] = []
        max_tiles: list[int] = []
        steps_list: list[int] = []

        for _ in range(num_episodes):
            obs, info = self.eval_env.reset()
            done = False
            while not done:
                valid_actions = self.eval_env.get_valid_actions()
                info["valid_actions"] = valid_actions
                action = self.agent.select_action(obs, info, training=False)
                obs, _, terminated, truncated, info = self.eval_env.step(action)
                done = terminated or truncated
            scores.append(info["score"])
            max_tiles.append(info["max_tile"])
            steps_list.append(info["steps"])

        return {
            "avg_score": float(np.mean(scores)),
            "best_score": int(np.max(scores)),
            "avg_max_tile": float(np.mean(max_tiles)),
            "best_max_tile": int(np.max(max_tiles)),
            "avg_steps": float(np.mean(steps_list)),
        }

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def save_checkpoint(self, filename: str, episode: int) -> None:
        path = os.path.join(self.save_dir, filename)
        import torch
        checkpoint = {
            "model_state_dict": self.agent.q_net.state_dict(),
            "target_state_dict": self.agent.target_net.state_dict(),
            "optimizer_state_dict": self.agent.optimizer.state_dict(),
            "config": self.config,
            "global_step": self.global_step,
            "episode": episode,
            "best_eval_score": self.best_eval_score,
        }
        torch.save(checkpoint, path)
        # Also save config as JSON
        config_path = os.path.join(self.save_dir, "config.json")
        serializable = {k: v for k, v in self.config.items()}
        with open(config_path, "w") as f:
            json.dump(serializable, f, indent=2)

    def load_checkpoint(self, path: str) -> None:
        import torch
        checkpoint = torch.load(path, map_location=self.agent.device)
        self.agent.q_net.load_state_dict(checkpoint["model_state_dict"])
        self.agent.target_net.load_state_dict(checkpoint["target_state_dict"])
        self.agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint.get("global_step", 0)
        self.best_eval_score = checkpoint.get("best_eval_score", -float("inf"))
