"""Quick environment interface inspection script."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from game2048.env import Game2048Env
from game2048.types import LEFT, ACTION_NAMES


def main() -> None:
    env = Game2048Env(seed=42)
    obs, info = env.reset()

    print("=== Environment Inspection ===\n")
    print(f"Initial obs (log2):\n{obs}\n")
    print(f"Initial info:\n{json.dumps(info, indent=2, default=str)}\n")

    # Try a few actions
    for action in [LEFT, LEFT, LEFT]:
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Action: {ACTION_NAMES[action].upper()}")
        print(f"Reward: {reward}")
        print(f"Terminated: {terminated}")
        print(f"Truncated: {truncated}")
        print(f"Info:\n{json.dumps(info, indent=2, default=str)}\n")

    print("=== Render ===\n")
    print(env.render())


if __name__ == "__main__":
    main()
