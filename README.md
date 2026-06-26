# RL-Ready 2048

A lightweight 2048 implementation with a playable terminal interface and a Gym-like environment API for reinforcement learning experiments.

## Install

```bash
pip install -e .
```

## Human Play

```bash
python scripts/play.py
```

Controls:
- **W** = Up
- **A** = Left
- **S** = Down
- **D** = Right
- **R** = Restart
- **Q** = Quit

## Random Agent

```bash
python scripts/run_random.py --episodes 1000 --seed 42
```

## Environment API

```python
from game2048.env import Game2048Env

env = Game2048Env(seed=42)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(2)  # LEFT
print(obs)
print(reward)
print(info)
```

### Actions

| Action | Value |
|--------|-------|
| UP     | 0     |
| DOWN   | 1     |
| LEFT   | 2     |
| RIGHT  | 3     |

### Observation

By default the observation uses log2 encoding: `2→1, 4→2, 8→3, …, 0→0`.
The raw board is always available in `info["board"]`.

## Environment Inspection

```bash
python scripts/inspect_env.py
```

## Run Tests

```bash
pytest
```

## Roadmap

- Heuristic agent
- DQN agent
- Replay buffer
- Training curves
- Web UI
