"""ORGANIZERS ONLY: the held-out Part b bots. Never put this file in the handout.

Each held-out bot is the alpha-beta search of the handout engine with the
stronger leaf value of organizer/strong.c (threat parity, blocked and
stacked threats), searched as deep as a node budget allows, and a one-move
heuristic that picks among the search's best moves. Students know the
handout engine and its bots, but neither strong.c nor these settings.

    from organizer.heldout import heldout_bots
    bots = heldout_bots()                 # {name: StrongBot}; each has choose(board)
"""

from __future__ import annotations

import ctypes
import pathlib
import sys
from functools import lru_cache

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from connectk.core import BotParams, _compile, _ptr, bot_params, get_game  # noqa: E402

STRONG_C = pathlib.Path(__file__).with_name("strong.c")


class StrongParams(ctypes.Structure):
    """Mirror of StrongParams in strong.c: weights of the threat terms."""
    _fields_ = [(name, ctypes.c_float) for name in ("parity", "off_parity", "blocked", "stacked", "blend")]


# The handout's threat-space search and Monte Carlo tree search are Part a bots (threats, mcts). The held-out
# bots never use them: their edge is strong.c's leaf value, which the handout does not contain.
PART_A_ONLY = ("vcf", "playouts")

A6 = [0, 1, 4, 16, 64, 256, 1024]
FLAT = [0, 1, 3, 9, 27, 81, 81]                   # search line values: each stone triples a line's value
THREATS = dict(parity=600.0, off_parity=120.0, blocked=20.0, stacked=2000.0, blend=20.0)
PLANNER = dict(attack=A6, defense=[0, 1.2, 4.8, 19.2, 76.8, 307.2, 0], lookahead=0.8)

# name: (search parameters, threat weights, heuristic among the search's best moves). All play Connect 6.
# Measured (organizer/calibrate.py): each scores about 0.7-0.8 against the strongest handout bots,
# and loses only a few games in 100 to them; most of the rest are draws.
HELDOUT = {
    "h_blend":    (dict(attack=FLAT, depth=60, max_nodes=60_000), THREATS, PLANNER),
    "h_deep":     (dict(attack=FLAT, depth=60, max_nodes=200_000), THREATS, PLANNER),
    "h_fortress": (dict(attack=FLAT, defense_ratio=1.1, depth=60, max_nodes=60_000), THREATS,
                   dict(attack=[0.5 * a for a in A6], defense=[0, 3, 12, 48, 192, 768, 0], lookahead=0.3)),
    "h_hunter":   (dict(attack=FLAT, depth=60, max_nodes=60_000), {**THREATS, "stacked": 3000.0, "blend": 10.0},
                   dict(attack=A6, defense=[0, 1, 4, 16, 64, 256, 0], lookahead=0.5, stack=1.0)),
}


@lru_cache(maxsize=None)
def strong_lib(game="connect6"):
    so = ctypes.CDLL(str(_compile(get_game(game), STRONG_C)))
    so.strong_bot_move.restype = ctypes.c_int32
    so.strong_bot_move.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(BotParams),
                                   ctypes.POINTER(StrongParams), ctypes.POINTER(BotParams), ctypes.c_void_p]
    return so


class StrongBot:
    """A held-out bot: choose(board) -> column."""

    def __init__(self, name, game="connect6", seed=0, style=None, threats=None, heuristic=None):
        self.name, self.game = name, get_game(game)
        self.seed, self.style, self.threats, self.heuristic = seed, dict(style), dict(threats), dict(heuristic or {})
        for settings in (self.style, self.heuristic):
            if any(settings.get(k) for k in PART_A_ONLY):
                raise ValueError(f"{name}: held-out bots may not use the Part a algorithms {PART_A_ONLY}")
        self.params = bot_params(self.game, **self.style)
        self.weights = StrongParams(**self.threats)
        self.h_params = bot_params(self.game, **self.heuristic)
        self.rng = np.array([(seed * 0x9E3779B97F4A7C15 + 7) % 2**64], dtype=np.uint64)

    def choose(self, board):
        cells = np.ascontiguousarray(board.grid, dtype=np.int8)
        col = strong_lib(self.game.name).strong_bot_move(_ptr(cells), board.player, board.last,
                                                         ctypes.byref(self.params), ctypes.byref(self.weights),
                                                         ctypes.byref(self.h_params), _ptr(self.rng))
        if col < 0:
            raise ValueError("the game is over")
        return int(col)

    def __reduce__(self):                      # picklable, for grader worker processes
        return (StrongBot, (self.name, self.game.name, self.seed, self.style, self.threats, self.heuristic))


def heldout_bots(seed=0, names=None):
    names = list(HELDOUT) if names is None else names
    return {n: StrongBot(n, "connect6", seed * 1000 + i, *HELDOUT[n]) for i, n in enumerate(names)}
