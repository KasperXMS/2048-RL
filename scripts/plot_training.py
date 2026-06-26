"""Plot training curves from a training_log.csv file."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training curves")
    parser.add_argument("--log", type=str, required=True, help="Path to training_log.csv")
    parser.add_argument("--window", type=int, default=100, help="Moving average window")
    args = parser.parse_args()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        print("matplotlib and pandas are required for plotting. Install with:")
        print("  pip install matplotlib pandas")
        sys.exit(1)

    df = pd.read_csv(args.log)
    log_dir = os.path.dirname(args.log)

    episodes = df["episode"].values

    # Score curve
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, df["score"].values, alpha=0.3, label="Episode score", color="blue")
    if len(df) >= args.window:
        rolling = df["score"].rolling(window=args.window, min_periods=1).mean()
        ax.plot(episodes, rolling.values, label=f"MA({args.window})", color="blue", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Score")
    ax.set_title("Training Score")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(log_dir, "score_curve.png"), dpi=150)
    print(f"Saved score_curve.png")
    plt.close(fig)

    # Max tile curve
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, df["max_tile"].values, alpha=0.3, label="Max tile", color="green")
    if len(df) >= args.window:
        rolling = df["max_tile"].rolling(window=args.window, min_periods=1).mean()
        ax.plot(episodes, rolling.values, label=f"MA({args.window})", color="green", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Max Tile")
    ax.set_title("Max Tile Over Training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(log_dir, "max_tile_curve.png"), dpi=150)
    print(f"Saved max_tile_curve.png")
    plt.close(fig)

    # Loss curve
    if "mean_loss" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        loss_vals = df["mean_loss"].fillna(0).values
        ax.plot(episodes, loss_vals, alpha=0.3, label="Loss", color="red")
        if len(df) >= args.window:
            rolling = df["mean_loss"].rolling(window=args.window, min_periods=1).mean()
            ax.plot(episodes, rolling.values, label=f"MA({args.window})", color="red", linewidth=2)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Loss")
        ax.set_title("Training Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(log_dir, "loss_curve.png"), dpi=150)
        print(f"Saved loss_curve.png")
        plt.close(fig)

    # Epsilon curve
    if "epsilon" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(episodes, df["epsilon"].values, color="purple", linewidth=2)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Epsilon")
        ax.set_title("Exploration (Epsilon)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(log_dir, "epsilon_curve.png"), dpi=150)
        print(f"Saved epsilon_curve.png")
        plt.close(fig)

    print("All plots saved.")


if __name__ == "__main__":
    main()
