"""Run a random agent for multiple episodes and print summary statistics."""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from agents.random_agent import RandomAgent
from game2048.env import Game2048Env


def main() -> None:
    parser = argparse.ArgumentParser(description="Run random agent on 2048")
    parser.add_argument("--episodes", type=int, default=1000, help="Number of episodes")
    parser.add_argument("--seed", type=int, default=None, help="Environment seed")
    parser.add_argument("--max-steps", type=int, default=None, help="Max steps per episode")
    args = parser.parse_args()

    env = Game2048Env(seed=args.seed, max_steps=args.max_steps)
    agent = RandomAgent(seed=args.seed)

    scores: list[int] = []
    max_tiles: list[int] = []
    steps_list: list[int] = []

    for episode in range(args.episodes):
        obs, info = env.reset()
        done = False
        while not done:
            action = agent.select_action(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        scores.append(info["score"])
        max_tiles.append(info["max_tile"])
        steps_list.append(info["steps"])

        if (episode + 1) % max(1, args.episodes // 10) == 0:
            print(f"Episode {episode + 1}/{args.episodes} done")

    print(f"\nEpisodes: {args.episodes}")
    print(f"Average score: {sum(scores) / len(scores):.1f}")
    print(f"Best score: {max(scores)}")
    print(f"Average max tile: {sum(max_tiles) / len(max_tiles):.1f}")
    print(f"Best max tile: {max(max_tiles)}")
    print(f"Average steps: {sum(steps_list) / len(steps_list):.1f}")


if __name__ == "__main__":
    main()
