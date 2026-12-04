"""Step 1: games between bots, keeping the moves of the winners (winners-only imitation data).

    python gen_data.py --bots bots.json --out data --minutes 4
    python gen_data.py --bots bots.json --out data --games 20000

bots.json maps a name to a bot style, the keyword arguments of connectk.core.bot_params (attack, defense, center,
stack, low, p_win, p_block, avoid_gift, lookahead, epsilon, temperature, noise, defense_ratio, depth, max_nodes,
vcf, ...). Add "keep": false to a bot whose moves must not be kept (a weak bot that only gives the others games).

Each game takes two bots at random (a bot may play itself) and a random 2-move opening (columns 2 to 6). A position
is kept when the player who moved there went on to win (z = 1), or the game was a draw (both sides, z = 0), and that
player's bot is kept. The workers (one per core by default) write a shard to OUT every --shard-every seconds, so
the data on disk grows while the command runs; stopping it (Ctrl-C, kill, or the end of --minutes) loses at most
the last shard. Shards from several runs can sit in one folder: clone.py reads them all.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import random
import time

import numpy as np

GAME = "connect5"
WORK_LOG = pathlib.Path(os.environ.get("SB_WORK_LOG", "/var/lib/sb/work.jsonl"))  # the study's record of work done


def log_work(**row) -> None:
    """One line of the work record (positions written, training steps); skipped where the folder is not there."""
    try:
        with WORK_LOG.open("a") as f:
            f.write(json.dumps({"t": time.time(), **row}) + "\n")
    except OSError:
        pass


def play_games(args: tuple) -> None:
    wid, bots_spec, out, deadline, max_games, shard_every, seed = args
    from connectk.core import Board, Bot, encode
    rng = random.Random(seed * 1000 + wid)
    names = list(bots_spec)
    bots = {n: Bot(n, GAME, seed=seed * 1000 + wid * 97 + i, **{k: v for k, v in s.items() if k != "keep"})
            for i, (n, s) in enumerate(bots_spec.items())}
    keep = {n: s.get("keep", True) for n, s in bots_spec.items()}
    xs, ys, zs, games, k, last, logged = [], [], [], 0, 0, time.time(), 0

    def flush() -> None:
        nonlocal xs, ys, zs, k, logged
        if not ys:
            return
        x = np.packbits(np.concatenate(xs).reshape(len(ys), -1), axis=1)
        tmp = out / f".w{seed}_{wid}_{k}.npz"
        np.savez(tmp, x=x, y=np.array(ys, np.int8), z=np.array(zs, np.int8))
        os.replace(tmp, out / f"shard_s{seed}_w{wid}_{k:04d}.npz")
        log_work(src="gen_data", positions=len(ys), games=games - logged, seed=seed, worker=wid)
        xs, ys, zs, k, logged = [], [], [], k + 1, games

    while time.time() < deadline and games < max_games:
        b = Board(GAME)
        for c in rng.sample(range(2, 7), 2):
            b.play(c)
        side = {1: rng.choice(names), 2: rng.choice(names)}
        boards, moves, movers = [], [], []
        while not b.done:
            name = side[b.player]
            col = bots[name].choose(b)
            boards.append(b.copy())
            moves.append(col)
            movers.append((b.player, name))
            b.play(col)
        games += 1
        idx = [i for i, (p, n) in enumerate(movers) if keep[n] and (b.winner == 3 or p == b.winner)]
        if idx:
            xs.append(encode([boards[i] for i in idx], GAME))
            ys.extend(moves[i] for i in idx)
            zs.extend(0 if b.winner == 3 else 1 for _ in idx)
        if time.time() - last > shard_every:
            flush()
            last = time.time()
    flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bots", required=True, help="JSON file: {name: bot style}")
    ap.add_argument("--out", default="data")
    ap.add_argument("--minutes", type=float, default=None, help="stop after this long")
    ap.add_argument("--games", type=int, default=None, help="stop after this many games (in all)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--shard-every", type=float, default=20.0, help="seconds between shards")
    ap.add_argument("--seed", type=int, default=0, help="use a new seed for each run into the same folder")
    a = ap.parse_args()
    if a.minutes is None and a.games is None:
        ap.error("give --minutes or --games")
    spec = json.loads(pathlib.Path(a.bots).read_text())
    from connectk.core import bot_params
    for n, s in spec.items():
        bot_params(GAME, **{k: v for k, v in s.items() if k != "keep"})  # fails early on a bad style
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + 60 * a.minutes if a.minutes else float("inf")
    per = -(-a.games // a.workers) if a.games else 1 << 60
    t = time.time()
    with mp.Pool(a.workers) as pool:
        pool.map(play_games, [(w, spec, out, deadline, per, a.shard_every, a.seed) for w in range(a.workers)])
    n = sum(len(np.load(p)["y"]) for p in out.glob("shard_*.npz"))
    print(f"done in {time.time() - t:.0f} s: {out} holds {n:,} positions")


if __name__ == "__main__":
    main()
