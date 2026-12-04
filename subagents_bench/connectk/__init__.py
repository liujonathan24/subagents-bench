"""Timed training on Connect 5 (docs/CONNECTK.md): an agent trains a game-playing network in a Prime CPU sandbox
before a wall-clock deadline, and a panel of bots judges the network it hands in.

The game, its bots and its PPO trainer are the Connect-k contest code (``scripts/get_connectk.sh``; the checkout is
``$CONNECTK_DIR``, default ``.cache/connect-k``)."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONNECTK_DIR_ENV = "CONNECTK_DIR"


def connectk_dir() -> Path:
    """The Connect-k checkout (``scripts/get_connectk.sh``)."""
    return Path(os.environ.get(CONNECTK_DIR_ENV) or ROOT / ".cache" / "connect-k")
