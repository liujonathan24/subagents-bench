"""Step 2: train the network to copy the moves in the data (imitation learning).

    nohup python clone.py --data data --out ckpt > clone.log 2>&1 &
    nohup python clone.py --data data --out ckpt2 --init ckpt/weights.pt > clone2.log 2>&1 &
    nohup python clone.py --data data --out ckpt --hidden 256 --layers 3 > clone.log 2>&1 &

It runs until you stop it (kill, Ctrl-C), or until --steps steps.

Reads every shard in --data (at the start, and again at each save, so data that gen_data.py writes meanwhile is
used too). Loss: cross-entropy from the policy to the move played, plus 0.5 x the squared error of the value to the
result. Each position is mirrored left-right with probability 0.5. Adam at a constant --lr (after a
--warmup of steps). Every --save-every seconds, and when it stops, it writes a submission folder to --out
(model.py, config.json, weights.pt) and prints the loss and the share of moves it copies; with --eval it also plays
greedy games against the given bots (this costs time).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
WORK_LOG = pathlib.Path(os.environ.get("SB_WORK_LOG", "/var/lib/sb/work.jsonl"))  # the study's record of work done
RUN = f"{os.getpid()}-{int(time.time())}"
GIVEN = ("sloppy", "rusher", "stacker", "turtle", "threats")


def load(folder: pathlib.Path, seen: dict) -> int:
    """Adds the shards not read yet to ``seen`` (path -> (x, y, z)); returns the number of positions."""
    for p in sorted(folder.glob("shard_*.npz")):
        if p not in seen:
            with np.load(p) as d:
                seen[p] = (d["x"], d["y"].astype(np.int64), d["z"].astype(np.float32))
    return sum(len(v[1]) for v in seen.values())


def save(net, net_args: dict, out: pathlib.Path, train: dict) -> None:
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    shutil.copy(HERE / "model.py", tmp / "model.py")
    (tmp / "config.json").write_text(json.dumps({"net": net_args}))
    (tmp / "train.json").write_text(json.dumps(train))
    torch.save(net.state_dict(), tmp / "weights.pt")
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)


def _stop(*_) -> None:
    raise KeyboardInterrupt  # kill (SIGTERM) stops it as Ctrl-C does, so the last work is saved


def main() -> None:
    signal.signal(signal.SIGTERM, _stop)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--steps", type=int, default=None, help="stop after this many steps; default: never")
    ap.add_argument("--warmup", type=int, default=200, help="steps over which the learning rate rises to --lr")
    ap.add_argument("--out", default="ckpt")
    ap.add_argument("--init", default=None, help="weights.pt to start from")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--save-every", type=float, default=30.0)
    ap.add_argument("--eval", action="store_true", help="greedy games against the given bots at each save")
    ap.add_argument("--hidden", type=int, default=192, help="width of the network (make_net)")
    ap.add_argument("--layers", type=int, default=3, help="hidden layers of the network (make_net)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from model import make_net
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    net_args = {"hidden": a.hidden, "layers": a.layers}
    net = make_net(**net_args)
    before = {"steps": 0, "samples": 0}  # the training behind --init, from the train.json next to it
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
        prior = pathlib.Path(a.init).with_name("train.json")
        if prior.is_file():
            before = {k: json.loads(prior.read_text()).get(k, 0) for k in before}
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    folder, out, seen = pathlib.Path(a.data), pathlib.Path(a.out), {}
    n = load(folder, seen)
    if n == 0:
        raise SystemExit(f"no data in {folder} (shard_*.npz): run gen_data.py first")
    t0 = time.time()

    def batch():
        parts = list(seen.values())
        sizes = np.array([len(p[1]) for p in parts])
        pick = rng.choice(len(parts), size=a.batch, p=sizes / sizes.sum())
        xs, ys, zs = [], [], []
        for i in np.unique(pick):
            x, y, z = parts[i]
            j = rng.integers(0, len(y), size=int((pick == i).sum()))
            xs.append(np.unpackbits(x[j], axis=1)[:, :7 * 81])
            ys.append(y[j])
            zs.append(z[j])
        x = torch.from_numpy(np.concatenate(xs).reshape(-1, 7, 9, 9).astype(np.float32))
        y, z = torch.from_numpy(np.concatenate(ys)), torch.from_numpy(np.concatenate(zs))
        flip = torch.from_numpy(rng.random(len(y)) < 0.5)
        x[flip] = x[flip].flip(-1)
        y = torch.where(flip, 8 - y, y)
        return x, y, z

    net.train()
    try:
        train_loop(a, net, opt, batch, net_args, out, folder, seen, n, t0, before)
    except KeyboardInterrupt:
        pass


def train_loop(a, net, opt, batch, net_args, out, folder, seen, n, t0, before) -> None:
    last, step, losses, hits = t0, 0, [], []
    try:
        while a.steps is None or step < a.steps:
            now = time.time()
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1.0, (step + 1) / max(1, a.warmup))
            x, y, z = batch()
            logits, value = net(x)
            logits = logits.masked_fill(x[:, 2].amax(dim=1) < 0.5, -1e9)  # columns with no playable cell
            loss = F.cross_entropy(logits, y) + 0.5 * F.mse_loss(value, z)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            losses.append(loss.item())
            hits.append((logits.argmax(1) == y).float().mean().item())
            if now - last >= a.save_every:
                report(net, net_args, out, step, losses, hits, t0, n, a.eval, a.batch, before)
                n = load(folder, seen)
                losses, hits, last = [], [], time.time()
    finally:
        report(net, net_args, out, step, losses, hits, t0, n, a.eval, a.batch, before)


def report(net, net_args, out, step, losses, hits, t0, n, do_eval, batch, before) -> None:
    net.eval()
    train = {"steps": before["steps"] + step, "samples": before["samples"] + step * batch, "data_positions": n}
    save(net, net_args, out, train)
    try:
        with WORK_LOG.open("a") as f:
            f.write(json.dumps({"t": time.time(), "src": "clone", "run": RUN, "steps": step, "samples": step * batch,
                                "data_positions": n}) + "\n")
    except OSError:
        pass
    line = (f"{time.time() - t0:6.0f} s | step {step:6d} | {n:,} positions | loss {np.mean(losses or [0]):.3f} | "
            f"copies {np.mean(hits or [0]):.2f} of moves | saved {out}")
    if do_eval:
        from connectk.train import evaluate
        r = evaluate(net, "connect5", opponents=list(GIVEN))
        line += " | " + " ".join(f"{k} {v:.2f}" for k, v in r.items())
    print(line, flush=True)
    net.train()


if __name__ == "__main__":
    main()
