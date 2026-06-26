"""Human-playable 2048 terminal game."""

import os
import sys

# Ensure project root is on the path so ``game2048`` is importable.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from game2048.env import Game2048Env
from game2048.types import KEY_TO_ACTION


def clear_screen() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def main() -> None:
    env = Game2048Env()
    obs, info = env.reset()

    while True:
        clear_screen()
        print(env.render())

        if info.get("terminated", False):
            print("\nGame Over!")
            print("Press R to restart or Q to quit.")
            key = input("> ").strip().lower()
            if key == "q":
                break
            elif key == "r":
                obs, info = env.reset()
                continue
            else:
                continue

        print("\nControls: W=Up  A=Left  S=Down  D=Right  R=Restart  Q=Quit")
        key = input("Move: ").strip().lower()

        if key == "q":
            break
        elif key == "r":
            obs, info = env.reset()
            continue
        elif key in KEY_TO_ACTION:
            action = KEY_TO_ACTION[key]
            obs, reward, terminated, truncated, info = env.step(action)
        else:
            continue


if __name__ == "__main__":
    main()
