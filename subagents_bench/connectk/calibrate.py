"""Elo of the Connect 5 bots: a round robin of the 13 handout bots and connect-k's 4 held-out bots, cut to lines of 5
(:func:`subagents_bench.connectk.panel.strong_bots`). The panel (:mod:`subagents_bench.connectk.panel`) was dealt
from its table (``data/connectk/calibration_connect5.txt``).

    python -m subagents_bench.connectk.calibrate --openings 16 --workers 14     # 32 games per pair, ~6 min on 14 cores

Each pair plays in its own process on one thread (set OMP_NUM_THREADS=1).
"""

from __future__ import annotations

import argparse
import itertools
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .panel import GAME, STRONG, import_connectk, strong_bots


def players() -> dict:
    import_connectk()
    from connectk.core import make_bots
    pool = make_bots(GAME)
    pool.update(strong_bots(STRONG))
    return pool


def _pair(args: tuple) -> tuple:
    a, b, n, seed = args
    import_connectk()
    from connectk.play import make_openings, play_match
    pool = players()
    r = play_match(pool[a], pool[b], GAME, make_openings(GAME, n, seed=seed))
    return a, b, r.wins, r.draws, r.losses


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--openings", type=int, default=16, help="openings per pair, each played with both colors")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    import_connectk()
    from connectk.play import Table, elo_ratings
    names = list(players())
    idx = {n: i for i, n in enumerate(names)}
    wins, draws = np.zeros((len(names), len(names))), np.zeros((len(names), len(names)))
    jobs = [(a, b, args.openings, args.seed) for a, b in itertools.combinations(names, 2)]
    t = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for a, b, w, d, l in ex.map(_pair, jobs):
            i, j = idx[a], idx[b]
            wins[i, j], wins[j, i] = w, l
            draws[i, j] = draws[j, i] = d
    print(f"{GAME}: {2 * args.openings} games per pair, {time.time() - t:.0f} s")
    print(Table(names, wins, draws, elo_ratings(wins, draws, (names.index("random"), 0.0))))


if __name__ == "__main__":
    main()
