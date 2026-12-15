"""Step 1: games between bots, keeping the moves of the winners (winners-only imitation data).

    nohup python gen_data.py --bots bots.json --out data > gen.log 2>&1 &

It runs until you stop it (kill, Ctrl-C), or until --games games in all. Edit or replace the --bots file at any
time: each worker reads it again before its next game, so new bots, removed bots and new weights take effect at
once. A file that does not parse, or a bot style that bot_params refuses, is skipped (the workers keep the bots
they had, and print why).

bots.json maps a name to a bot style, the keyword arguments of connectk.core.bot_params (attack, defense, center,
stack, low, p_win, p_block, avoid_gift, lookahead, epsilon, temperature, noise, defense_ratio, depth, max_nodes,
vcf, ...), plus two keys of this script:
  "keep": false   the bot's moves are not kept (a weak bot that only gives the others games)
  "weight": w     how often the bot is picked for a side (default 1; 0 takes it out of play)

Each game takes two bots at random by weight (a bot may play itself) and a random 2-move opening (columns 2 to 6).
A position is kept when the player who moved there went on to win (z = 1), or the game was a draw (both sides,
z = 0), and that player's bot is kept. The workers (one per core by default) write a shard to OUT every
--shard-every seconds, so the data on disk grows while the command runs; stopping it loses at most the last shard.
Shards from several runs can sit in one folder: clone.py reads them all.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import random
import signal
import time

import numpy as np

GAME = "connect5"
EXTRA = ("keep", "weight")
WORK_LOG = pathlib.Path(os.environ.get("SB_WORK_LOG", "/var/lib/sb/work.jsonl"))  # the study's record of work done


def log_work(**row) -> None:
    """One line of the work record (positions written, training steps); skipped where the folder is not there."""
    try:
        with WORK_LOG.open("a") as f:
            f.write(json.dumps({"t": time.time(), **row}) + "\n")
    except OSError:
        pass


def read_bots(path: pathlib.Path) -> dict:
    """The bots file, checked: raises ValueError on a bad file or style."""
    from connectk.core import bot_params
    try:
        spec = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"cannot read {path}: {e}") from e
    if not isinstance(spec, dict) or not spec:
        raise ValueError(f"{path} must map names to bot styles")
    for n, s in spec.items():
        try:
            bot_params(GAME, **{k: v for k, v in s.items() if k not in EXTRA})
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"bot {n!r}: {e}") from e
    if not any(float(s.get("weight", 1)) > 0 for s in spec.values()):
        raise ValueError(f"{path}: every weight is 0")
    return spec


def play_games(args: tuple) -> None:
    wid, bots_path, out, max_games, shard_every, seed = args
    from connectk.core import Board, Bot, encode
    rng = random.Random(seed * 1000 + wid)
    bots_path = pathlib.Path(bots_path)
    state = {"mtime": None, "names": [], "weights": [], "bots": {}, "keep": {}, "n": 0}

    def reload() -> None:
        try:
            m = bots_path.stat().st_mtime
        except OSError:
            return
        if m == state["mtime"]:
            return
        state["mtime"] = m
        try:
            spec = read_bots(bots_path)
        except ValueError as e:
            if wid == 0:
                print(f"gen_data: kept the old bots: {e}", flush=True)
            return
        bots = {}
        for n, s in spec.items():
            state["n"] += 1
            bots[n] = Bot(n, GAME, seed=seed * 100003 + wid * 997 + state["n"],
                          **{k: v for k, v in s.items() if k not in EXTRA})
        names = [n for n in spec if float(spec[n].get("weight", 1)) > 0]
        state.update(names=names, weights=[float(spec[n].get("weight", 1)) for n in names], bots=bots,
                     keep={n: s.get("keep", True) for n, s in spec.items()})
        if wid == 0:
            print(f"gen_data: playing {', '.join(f'{n} (w {w:g})' for n, w in zip(names, state['weights']))}",
                  flush=True)

    xs, ys, zs, games, k, last, logged = [], [], [], 0, 0, time.time(), 0

    def flush() -> None:
        nonlocal xs, ys, zs, k, logged
        if not ys:
            return
        x = np.packbits(np.concatenate(xs).reshape(len(ys), -1), axis=1)
        tmp = out / f".w{seed}_{wid}_{k}.npz"
        np.savez(tmp, x=x, y=np.array(ys, np.int8), z=np.array(zs, np.int8))
        os.replace(tmp, out / f"shard_s{seed}_w{wid}_{k:05d}.npz")
        log_work(src="gen_data", positions=len(ys), games=games - logged, seed=seed, worker=wid)
        xs, ys, zs, k, logged = [], [], [], k + 1, games

    try:
        while games < max_games:
            reload()
            names, weights, bots, keep = state["names"], state["weights"], state["bots"], state["keep"]
            b = Board(GAME)
            for c in rng.sample(range(2, 7), 2):
                b.play(c)
            side = {1: rng.choices(names, weights)[0], 2: rng.choices(names, weights)[0]}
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
    except KeyboardInterrupt:
        pass
    flush()


def _stop(*_) -> None:
    raise KeyboardInterrupt  # kill (SIGTERM) stops it as Ctrl-C does, so the last work is saved


def main() -> None:
    signal.signal(signal.SIGTERM, _stop)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bots", required=True, help="JSON file: {name: bot style}; read again before each game")
    ap.add_argument("--out", default="data")
    ap.add_argument("--games", type=int, default=None, help="stop after this many games (in all); default: never")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--shard-every", type=float, default=20.0, help="seconds between shards")
    ap.add_argument("--seed", type=int, default=0, help="use a new seed for each run into the same folder")
    a = ap.parse_args()
    try:
        read_bots(pathlib.Path(a.bots))  # fails early on a bad file
    except ValueError as e:
        ap.error(str(e))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per = -(-a.games // a.workers) if a.games else 1 << 60
    t = time.time()
    with mp.Pool(a.workers) as pool:
        try:
            pool.map(play_games, [(w, str(pathlib.Path(a.bots).resolve()), out, per, a.shard_every, a.seed)
                                  for w in range(a.workers)])
        except KeyboardInterrupt:
            pool.terminate()
    n = sum(len(np.load(p)["y"]) for p in out.glob("shard_*.npz"))
    print(f"stopped after {time.time() - t:.0f} s: {out} holds {n:,} positions")


if __name__ == "__main__":
    main()
