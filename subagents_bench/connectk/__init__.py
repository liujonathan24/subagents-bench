"""Timed training on Connect 5 (docs/CONNECTK.md): an agent trains a game-playing network in a Prime CPU sandbox
before a wall-clock deadline, and a panel of bots judges the network it hands in.

The game, its bots and its PPO trainer are the Connect-k contest code, vendored at a pinned commit in
``third_party/connect-k`` (``$CONNECTK_DIR`` points elsewhere)."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONNECTK_DIR_ENV = "CONNECTK_DIR"


def connectk_dir() -> Path:
    """The Connect-k code: ``$CONNECTK_DIR``, or the vendored copy in ``third_party/connect-k``."""
    return Path(os.environ.get(CONNECTK_DIR_ENV) or ROOT / "third_party" / "connect-k")
