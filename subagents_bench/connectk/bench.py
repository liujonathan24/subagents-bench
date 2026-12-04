"""One timed training run with no agent: connect-k's PPO trainer for a fixed wall time on a pinned core count, then
the trained network against every bot. Runs inside a Prime sandbox (``scripts/connectk_bench.sh``) or locally.

    CORES=4 SEED=0 MINUTES=10 OPPONENTS=given OUT=result.json python -m subagents_bench.connectk.bench

OPPONENTS: ``all`` (the 13 handout bots, as notebook_a) or ``given`` (the panel's 5 given bots). The network and the
PPO settings are notebook_a's defaults (an MLP, hidden 192, 3 layers); evaluation is off during training, since it
would spend the wall clock. Threads are pinned to CORES. Writes one JSON: machine info, throughput, CPU time, and
the greedy score against each of the 13 handout bots and the strong held-out bot (25 openings, both colors).

For the oracle, the floor and the plateau budget (docs/CONNECTK.md, *Oracle and floor*):

- ``STARTER=1``: the task's starter settings (``handout/train.py``: its CONFIG and NET), the floor.
- ``CONFIG``: JSON of ``connectk.train.Config`` fields over the base (notebook_a's, or the starter's), e.g.
  ``{"lr": 3e-3, "n_envs": 512}``; ``NET``: JSON of ``make_net`` arguments (``{"hidden": 256}``).
- ``CHECKPOINT_EVERY``: seconds of wall time between copies of the weights; after training, each copy is scored on
  the panel (``CURVE_OPENINGS``, default 10), the learning curve ``curve`` in the JSON.
"""

from __future__ import annotations

import json
import os
import pathlib
import platform
import resource
import subprocess
import time

from .panel import GAME, GIVEN, HELDOUT, import_connectk, score_net


def make_net(hidden: int = 192, layers: int = 3):
    """notebook_a's default network: an MLP on planes 0-4 and the "I moved first" bit."""
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self, rows: int = 9, cols: int = 9):
            super().__init__()
            body, width = [], 5 * rows * cols + 1
            for _ in range(layers):
                body += [nn.Linear(width, hidden), nn.ReLU()]
                width = hidden
            self.body = nn.Sequential(*body)
            self.policy = nn.Linear(hidden, cols)
            self.value = nn.Sequential(nn.Linear(hidden, 1), nn.Tanh())

        def forward(self, x):
            h = self.body(torch.cat([x[:, :5].flatten(1), x[:, 6, 0, :1]], dim=1))
            return self.policy(h), self.value(h).squeeze(1)

    return Net()


def starter() -> tuple[dict, dict]:
    """The task's starter settings: (CONFIG, NET) of handout/train.py, read without running it."""
    import ast
    tree = ast.parse((pathlib.Path(__file__).with_name("handout") / "train.py").read_text())
    found = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
             for t in n.targets if isinstance(t, ast.Name) and t.id in ("CONFIG", "NET")}
    return found["CONFIG"], found["NET"]


def _sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001 - machine info is a label
        return f"error: {e}"


def machine() -> dict:
    import torch
    return {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
            "os_cpu_count": os.cpu_count(), "nproc": _sh("nproc 2>/dev/null"),
            "cpu_model": _sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2") or _sh("sysctl -n machdep.cpu.brand_string")}


def proc_stat() -> list[int]:
    """The first line of /proc/stat (user nice system idle iowait irq softirq steal ...), [] off Linux."""
    try:
        return [int(x) for x in pathlib.Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
    except (OSError, ValueError):
        return []


def steal_share(a: list[int], b: list[int]) -> float | None:
    """The share of the machine's CPU time that the host gave to others (steal) between two proc_stat()s."""
    if len(a) < 8 or len(b) < 8:
        return None
    d = [y - x for x, y in zip(a[:8], b[:8])]
    return d[7] / sum(d) if sum(d) else None


def cpu_seconds() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def variants(n: int, seed: int, styles: dict) -> dict[str, dict]:
    """n opponents made from the given bots by random changes to their settings: attack and defense weights and
    the temperature scaled by about x0.5 to x2, epsilon, p_block and lookahead moved a little, and the node
    budget of threats changed. No new kind of play (no mirror, no center preference): only the given bots' own
    settings move, so the held-out bots stay unseen."""
    import random
    rng, out = random.Random(1000 + seed), {}
    for i in range(n):
        name = GIVEN[i % len(GIVEN)]
        st = {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in styles[name].items()}
        for k in ("attack", "defense"):
            if k in st:
                f = [rng.lognormvariate(0, 0.35) for _ in st[k]]
                st[k] = [x * g for x, g in zip(st[k], f)]
        for k in ("temperature", "stack"):
            if k in st:
                st[k] *= rng.lognormvariate(0, 0.4)
        for k, lo, hi in (("epsilon", 0.0, 0.5), ("p_block", 0.2, 1.0), ("lookahead", 0.0, 1.0), ("low", 0.0, 1.0)):
            if k in st:
                st[k] = min(hi, max(lo, st[k] + rng.uniform(-0.2, 0.2)))
        if "max_nodes" in st:
            st["max_nodes"] = int(st["max_nodes"] * rng.choice((0.5, 1, 2, 3)))
        out[f"var{i}_{name}"] = st
    return out


def main() -> None:
    import numpy as np
    import torch
    import_connectk()
    from connectk.core import BOTS
    from connectk.train import Config, Trainer, n_parameters

    cores = int(os.environ["CORES"])
    seed = int(os.environ.get("SEED", "0"))
    minutes = float(os.environ.get("MINUTES", "10"))
    openings = int(os.environ.get("EVAL_OPENINGS", "25"))
    opponents = os.environ.get("OPPONENTS", "given")
    out = pathlib.Path(os.environ.get("OUT", f"bench_c{cores}_s{seed}.json"))
    if opponents not in ("all", "given"):
        raise SystemExit(f"OPPONENTS must be all or given, got {opponents!r}")

    use_starter = os.environ.get("STARTER") == "1"
    every = float(os.environ.get("CHECKPOINT_EVERY", "0") or 0)
    curve_openings = int(os.environ.get("CURVE_OPENINGS", "10"))
    if use_starter:
        base, net_args = starter()
    else:
        base = dict(n_envs=256, rollout=32, lr=1e-3, epochs=3, minibatch=2048, clip=0.2, ent_coef=0.01, gamma=0.99,
                    gae_lambda=0.95, opponents=None if opponents == "all" else {n: 1.0 for n in GIVEN})
        net_args = {}
    over, net_over = json.loads(os.environ.get("CONFIG") or "{}"), json.loads(os.environ.get("NET") or "{}")
    settings, net_args = {**base, **over}, {**net_args, **net_over}
    n_var, var_share = int(os.environ.get("VARIANTS", "0")), float(os.environ.get("VARIANT_SHARE", "0.5"))
    if n_var:  # extra opponents: variants of the given bots, var_share of the bot games, the rest as before
        var = variants(n_var, seed, BOTS[GAME])
        BOTS[GAME].update(var)
        opp = settings.get("opponents") or {n: 1.0 for n in GIVEN}
        tot = sum(opp.values())
        settings["opponents"] = {**{k: v * (1 - var_share) / tot for k, v in opp.items()},
                                 **{k: var_share / n_var for k in var}}

    torch.manual_seed(seed)
    net = make_net(**net_args)
    init = os.environ.get("INIT")
    if init:  # a warm start: weights of an earlier run (same NET)
        net.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
    cfg = Config(game=GAME, eval_every=0, log_every=10, threads=cores, env_threads=max(1, cores - 1), seed=seed,
                 **settings)
    t0, c0, st0 = time.perf_counter(), cpu_seconds(), proc_stat()
    trainer = Trainer(net, cfg)
    copies = []  # (wall seconds, updates, weights)
    end = t0 + 60 * minutes
    while (left := end - time.perf_counter()) > 0:
        trainer.run(minutes=(min(every, left) if every else left) / 60)
        if every:
            copies.append((time.perf_counter() - t0, trainer.update,
                           {k: v.detach().clone() for k, v in net.state_dict().items()}))
    wall, cpu, steal = time.perf_counter() - t0, cpu_seconds() - c0, steal_share(st0, proc_stat())

    t1 = time.perf_counter()
    names = tuple(BOTS[GAME]) + tuple(n for n in HELDOUT if n not in BOTS[GAME])
    scores = score_net(net, names, n_openings=openings, threads=cores)
    eval_s = time.perf_counter() - t1
    curve = []
    if copies:
        probe = make_net(**net_args)
        for t, updates, weights in copies:
            probe.load_state_dict(weights)
            s = score_net(probe, GIVEN + HELDOUT, n_openings=curve_openings, threads=cores)
            curve.append({"wall_seconds": t, "updates": updates, "given_score": float(np.mean([s[n] for n in GIVEN])),
                          "heldout_score": float(np.mean([s[n] for n in HELDOUT])), "scores": s})
    sps = [r["samples_per_s"] for r in trainer.history]
    mean = lambda ns: float(np.mean([scores[n] for n in ns]))  # noqa: E731
    result = {
        "cores": cores, "seed": seed, "minutes": minutes, "opponents": opponents, "machine": machine(),
        "starter": use_starter, "settings": settings, "net_args": net_args, "curve_openings": curve_openings,
        "curve": curve,
        "params": n_parameters(net), "updates": trainer.update, "samples": trainer.samples,
        "train_seconds": trainer.seconds, "wall_seconds": wall, "cpu_seconds": cpu, "cpu_util": cpu / wall / cores, "steal_share": steal,
        "samples_per_s_overall": trainer.samples / wall,
        "samples_per_s_logged": {"mean": float(np.mean(sps)), "min": float(np.min(sps)), "max": float(np.max(sps))},
        "eval_openings": openings, "eval_seconds": eval_s, "scores": scores,
        "handout_score": mean(tuple(BOTS[GAME])), "given_score": mean(GIVEN), "heldout_score": mean(HELDOUT),
        "history": [{k: r[k] for k in ("update", "samples", "seconds", "samples_per_s", "rollout_s", "learn_s")}
                    for r in trainer.history],
    }
    result.update(variants=n_var, variant_share=var_share if n_var else 0.0, init=init or None)
    if os.environ.get("SAVE"):
        torch.save(net.state_dict(), os.environ["SAVE"])
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("cores", "seed", "opponents", "updates", "samples_per_s_overall",
                                              "handout_score", "given_score", "heldout_score")}))


if __name__ == "__main__":
    main()
