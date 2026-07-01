# RL-Ready 2048

A lightweight 2048 implementation with a playable terminal interface, a Gym-like environment API, and a complete DQN training pipeline for reinforcement learning experiments.

## Features

- **Terminal game** — play 2048 in your terminal with WASD keys
- **Gym-like environment** — `reset()` / `step()` API with action masking and multiple observation modes
- **Vectorized envs** — run N envs in parallel for 2-3x faster data collection
- **Three agents** — Random, Heuristic (5-feature scoring), and DQN
- **DQN training pipeline** — replay buffer, target network, epsilon-greedy, checkpoint save/load, training logs
- **Unified evaluation** — compare all agents with max-tile distribution
- **Extensible** — Dueling DQN network included, ready for Double DQN / PPO / imitation learning

## Installation

### Option 1: Conda (recommended)

```bash
conda create -n rl-2048 python=3.11 -y
conda activate rl-2048
pip install -e ".[dev]"
```

### Option 2: Pip

```bash
pip install -e ".[dev]"
```

### GPU Acceleration (CUDA)

If your machine has an NVIDIA GPU, install the CUDA version of PyTorch for significantly faster training:

```bash
# CUDA 12.1 (most common)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8 (older GPUs)
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

Verify CUDA is available:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Training will automatically use GPU when available (`--device auto` is the default), or you can force it:

```bash
python scripts/train_dqn.py --device cuda --episodes 20000
```

> **Note:** Only DQN training benefits from GPU. The environment, heuristic agent, and evaluation are CPU-bound and run fine without CUDA.

## Quick Start

### Play as a Human

```bash
python scripts/play.py
```

Controls: **W** = Up, **A** = Left, **S** = Down, **D** = Right, **R** = Restart, **Q** = Quit

### Run Random Agent

```bash
python scripts/run_random.py --episodes 1000 --seed 42
```

### Train DQN

```bash
# Single env (baseline)
python scripts/train_dqn.py \
    --episodes 20000 \
    --seed 42 \
    --obs-mode onehot \
    --use-action-mask \
    --save-dir checkpoints/dqn_v1 \
    --log-dir logs/dqn_v1

# Vectorized envs — 2-3x faster data collection
python scripts/train_dqn.py \
    --episodes 20000 \
    --num-envs 8 \
    --seed 42 \
    --obs-mode onehot \
    --use-action-mask \
    --save-dir checkpoints/dqn_v1 \
    --log-dir logs/dqn_v1
```

<details>
<summary>Full training options</summary>

| Flag | Default | Description |
|------|---------|-------------|
| `--episodes` | 20000 | Max training episodes |
| `--seed` | 42 | Random seed |
| `--obs-mode` | onehot | `raw` / `log2` / `onehot` |
| `--max-tile-power` | 15 | One-hot channels (2^15 = 32768) |
| `--hidden-dim` | 256 | MLP hidden size |
| `--network-type` | mlp | `mlp` / `dueling` |
| `--lr` | 1e-4 | Learning rate |
| `--gamma` | 0.99 | Discount factor |
| `--batch-size` | 128 | Training batch size |
| `--buffer-capacity` | 100000 | Replay buffer size |
| `--num-envs` | 1 | Parallel envs for data collection (2-3x speedup) |
| `--learning-starts` | 5000 | Steps before training begins |
| `--target-update-interval` | 1000 | Target net sync interval |
| `--epsilon-start` | 1.0 | Initial exploration |
| `--epsilon-end` | 0.05 | Final exploration |
| `--epsilon-decay-steps` | 100000 | Decay duration |
| `--eval-interval` | 100 | Eval every N episodes |
| `--eval-episodes` | 50 | Episodes per eval |
| `--device` | auto | `cpu` / `cuda` / `auto` |
| `--use-action-mask` | True | Only sample/train on legal moves |
| `--no-action-mask` | — | Disable action masking |

</details>

### Evaluate Agents

```bash
# Random
python scripts/evaluate_agent.py --agent random --episodes 1000 --seed 42

# Heuristic
python scripts/evaluate_agent.py --agent heuristic --episodes 1000 --seed 42

# DQN (from checkpoint)
python scripts/evaluate_agent.py \
    --agent dqn \
    --checkpoint checkpoints/dqn_v1/best_model.pt \
    --episodes 1000 --seed 42
```

### Plot Training Curves

```bash
python scripts/plot_training.py --log logs/dqn_v1/training_log.csv
```

Outputs `score_curve.png`, `max_tile_curve.png`, `loss_curve.png`, `epsilon_curve.png` in the log directory.

## Environment API

```python
from game2048.env import Game2048Env

env = Game2048Env(seed=42, obs_mode="onehot")
obs, info = env.reset()
print(info["valid_actions"])  # e.g. [0, 2, 3]

obs, reward, terminated, truncated, info = env.step(2)  # LEFT
```

### Actions

| Action | Value |
|--------|-------|
| UP     | 0     |
| DOWN   | 1     |
| LEFT   | 2     |
| RIGHT  | 3     |

### Observation Modes

| Mode | Shape | Description |
|------|-------|-------------|
| `raw` | `(4, 4)` | Original tile values |
| `log2` | `(4, 4)` | `2→1, 4→2, 8→3, …, 0→0` |
| `onehot` | `(4, 4, 16)` | One-hot per tile level (default for DQN) |

Raw board always available in `info["board"]`.

### Action Masking

`info["valid_actions"]` contains actions that change the board. `env.get_valid_actions()` returns the same list without modifying state.

## Project Structure

```
rl-2048/
├── game2048/          # Core environment
│   ├── core.py        # Board logic, merge, spawn
│   ├── env.py         # Gym-like Game2048Env
│   ├── vec_env.py     # SyncVecEnv (N parallel envs)
│   ├── render.py      # Terminal rendering
│   └── types.py       # Action constants
├── agents/            # Agent implementations
│   ├── base.py        # BaseAgent / TrainableAgent
│   ├── random_agent.py
│   ├── heuristic_agent.py
│   └── dqn_agent.py
├── training/          # DQN pipeline
│   ├── config.py      # DEFAULT_DQN_CONFIG
│   ├── replay_buffer.py
│   ├── networks.py    # MLPDQN + DuelingDQN
│   ├── utils.py       # Reward transform
│   └── trainer.py     # DQNTrainer
├── scripts/           # Entry points
│   ├── play.py
│   ├── run_random.py
│   ├── inspect_env.py
│   ├── train_dqn.py
│   ├── evaluate_agent.py
│   └── plot_training.py
├── tests/             # 51 unit tests
├── checkpoints/       # Saved models
└── logs/              # Training logs
```

## Run Tests

```bash
pytest
```

## Roadmap

- [x] Phase 1: Terminal game + Gym-like env + Random agent
- [x] Phase 2: Heuristic agent + DQN pipeline + evaluation
- [ ] Double DQN
- [ ] Prioritized replay buffer
- [ ] n-step returns
- [ ] Heuristic imitation warm start
- [ ] PPO agent
- [ ] Web UI
