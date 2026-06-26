"""Terminal rendering for the 2048 board."""

from __future__ import annotations

import numpy as np


def render_board(
    board: np.ndarray,
    score: int,
    steps: int,
    max_tile: int,
) -> str:
    """Render the board as a human-readable string."""
    lines: list[str] = []
    lines.append(f"Score: {score}")
    lines.append(f"Max Tile: {max_tile}")
    lines.append(f"Steps: {steps}")

    size = board.shape[0]
    separator = "+------" * size + "+"

    for r in range(size):
        lines.append(separator)
        cells: list[str] = []
        for c in range(size):
            val = int(board[r, c])
            if val == 0:
                cells.append("")
            else:
                cells.append(str(val))
        row_str = "|  ".join(f"{cell:<5}" for cell in cells)
        lines.append("|" + row_str + "|")
    lines.append(separator)

    return "\n".join(lines)
