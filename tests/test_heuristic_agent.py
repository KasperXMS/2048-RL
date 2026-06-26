"""Tests for HeuristicAgent."""

import numpy as np

from agents.heuristic_agent import HeuristicAgent, evaluate_board
from game2048.env import Game2048Env


def test_select_action_returns_valid():
    agent = HeuristicAgent()
    env = Game2048Env(seed=42)
    obs, info = env.reset()
    action = agent.select_action(obs, info)
    assert action in info["valid_actions"]


def test_single_valid_action():
    """When only one action is valid, must return that action."""
    agent = HeuristicAgent()
    env = Game2048Env(seed=42)
    obs, info = env.reset()
    # Force a board where only LEFT is valid
    env.board.board = np.array(
        [[2, 2, 4, 8],
         [4, 8, 16, 32],
         [8, 16, 32, 64],
         [16, 32, 64, 128]],
        dtype=np.int32,
    )
    valid = env.get_valid_actions()
    info["valid_actions"] = valid
    info["board"] = env.board.board.copy()
    action = agent.select_action(obs, info)
    assert action in valid
    # Only LEFT should be valid here
    assert action == valid[0]


def test_evaluate_board_returns_float():
    board = np.array(
        [[2, 4, 8, 16],
         [0, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0]],
        dtype=np.int32,
    )
    score = evaluate_board(board, merge_score=4)
    assert isinstance(score, float)


def test_heuristic_does_not_modify_env():
    """HeuristicAgent.select_action() must not change the environment state."""
    agent = HeuristicAgent()
    env = Game2048Env(seed=42)
    obs, info = env.reset()
    board_before = env.board.copy_board()
    _ = agent.select_action(obs, info)
    board_after = env.board.copy_board()
    np.testing.assert_array_equal(board_before, board_after)
