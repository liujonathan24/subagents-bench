"""Training on a CPU: PPO against the bots (Part a), and self-play with a curriculum over the bots (Part b).

    trainer = Trainer(net, Config(game="connect5"))
    trainer.run(200)                    # 200 PPO updates; call again to train more
    plot(trainer.history)               # scores against each bot, losses, speed
    evaluate(net, "connect5")           # greedy play against every bot, both colors: {bot: score}

How one update works:

1. Rollout. `n_envs` games run at once in C (core.VecEnv). In each, the
   network (the learner) plays one color and an opponent the other: a C bot,
   or (with self_play > 0) a frozen copy of the network from the pool. The
   network picks a move in every game at once (one batched forward pass), the
   C code plays it and the opponents' replies. This repeats `rollout` times.
   A finished game restarts at once with a new opponent, drawn with the
   current opponent weights.
2. Advantages. The reward is +1 for a win, -1 for a loss, 0 for a draw, at
   the end of a game. GAE turns rewards and value estimates into advantages.
3. PPO. `epochs` passes over the rollout in minibatches: the clipped policy
   loss, a value loss, and an entropy bonus. Illegal columns are masked out.
4. Bookkeeping. Every `snapshot_every` updates a copy of the network joins
   the pool; every `curriculum_every` updates `curriculum(scores, update)`
   sets new opponent weights from the recent score against each bot; every
   `eval_every` seconds of training the network plays every bot greedily.

The network: net(x) -> (logits, value), where x is (B, N_PLANES, rows, cols)
float (see core.PLANES), logits is (B, cols) and value is (B,) in [-1, 1],
the expected result for the side to move.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import os
import pathlib
import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .core import BOTS, VecEnv, get_game
from .play import Table, elo_ratings, make_openings


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def uniform(scores, update):
    """The default curriculum: every bot equally often. scores: {bot: recent score}; returns {bot: weight}."""
    return {name: 1.0 for name in scores}


@dataclasses.dataclass
class Config:
    game: str = "connect5"

    # Games
    n_envs: int = 256                 # games played at once
    rollout: int = 32                 # learner moves per game per update (n_envs * rollout samples per update)
    opening_plies: int = 2            # random moves at the start of every game, for variety
    opponents: dict | None = None     # {bot: weight}; None: every bot of the game equally

    # Curriculum (Part b): new bot weights every curriculum_every updates; None keeps `opponents`
    curriculum: Callable | None = None
    curriculum_every: int = 5

    # Self-play (Part b): the share of games against frozen copies of the network
    self_play: float = 0.0
    snapshot_every: int = 10          # updates between new copies
    pool_size: int = 8                # the newest copies kept (older ones drop out)

    # PPO
    lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 3
    minibatch: int = 2048
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Evaluation and logging (in seconds of training, so the output does not depend on the speed)
    eval_every: float = 60            # greedy games against every bot (0: never)
    eval_openings: int = 16           # openings per bot (each played with both colors)
    log_every: float = 10             # a line of progress
    checkpoint_dir: str | None = None # save the pool copies in a new folder here (run-<date>/v1.pt, v2.pt, ...)

    # Machine
    threads: int | None = None        # torch threads (None: all cores)
    env_threads: int | None = None    # threads that play the games in C (None: all cores but one)
    seed: int = 0


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def masked_logits(logits, mask):
    """Illegal columns get a very low logit (not -inf, so entropies stay finite)."""
    return logits.masked_fill(~mask, -1e9)


def sample(logits, generator=None):
    """One column per row, sampled from softmax(logits) (Gumbel-max: fast, no Python loop)."""
    u = torch.rand(logits.shape, generator=generator).clamp_(1e-12, 1.0)
    return (logits - torch.log(-torch.log(u))).argmax(dim=1)


def to_input(obs):
    """Env observations (uint8 numpy) -> network input (float tensor)."""
    return torch.from_numpy(obs).float()


def frozen_copy(net):
    c = copy.deepcopy(net).eval()
    for p in c.parameters():
        p.requires_grad_(False)
    return c


def n_parameters(net):
    return sum(p.numel() for p in net.parameters())


def set_threads(threads=None):
    torch.set_num_threads(threads or os.cpu_count() or 1)


# ---------------------------------------------------------------------------
# The trainer
# ---------------------------------------------------------------------------

class Trainer:
    """Trains `net` in place. Call run(updates) as often as you like; the history keeps growing.

    trainer.history   list of dicts, one per logged update (see plot)
    trainer.pool      frozen copies of the network (self-play)
    trainer.run_dir   where this run saves its versions (with Config.checkpoint_dir)
    trainer.weights   the current opponent weights {kind: share of new games}
    """

    def __init__(self, net, cfg: Config):
        self.net, self.cfg = net, cfg
        self.game = get_game(cfg.game)
        set_threads(cfg.threads)
        torch.manual_seed(cfg.seed)
        self.gen = torch.Generator().manual_seed(cfg.seed)
        self.bots = dict(BOTS[self.game.name])
        self.bot_names = list(self.bots)
        self.bot_weights = dict(cfg.opponents) if cfg.opponents else {n: 1.0 for n in self.bot_names}
        external = [f"self{i}" for i in range(cfg.pool_size)] if cfg.self_play > 0 else []
        self.pool = [None] * len(external)            # slot i: a frozen copy, or None
        self.versions = [None] * len(external)        # the version number in each slot
        self.version = 0
        self.env = VecEnv(self.game, cfg.n_envs, bots=self.bots, external=external,
                          opening_plies=cfg.opening_plies, threads=cfg.env_threads, seed=cfg.seed)
        self.opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
        self.update, self.samples, self.seconds = 0, 0, 0.0
        self.history = []
        self.scores = {k: 0.5 for k in self.env.kinds}  # recent score per opponent kind (moving average)
        self._seen = set()                              # kinds with at least one finished game
        self._next_log, self._next_eval = cfg.log_every, cfg.eval_every   # in seconds of training
        self._tally = {}
        self.run_dir = None                             # each run saves its versions in a folder of its own
        if cfg.checkpoint_dir:
            self.run_dir = pathlib.Path(cfg.checkpoint_dir) / time.strftime("run-%Y%m%d-%H%M%S")
            self.run_dir.mkdir(parents=True, exist_ok=True)
        if cfg.self_play > 0:
            self.snapshot()
        self._apply_weights()
        self.env.reset(self._external)

    # ---- opponents ------------------------------------------------------

    def snapshot(self):
        """Add a frozen copy of the network to the pool (it replaces the oldest when the pool is full)."""
        self.version += 1
        slot = (self.version - 1) % len(self.pool)
        self.pool[slot] = frozen_copy(self.net)
        self.versions[slot] = self.version
        if self.run_dir:
            self.save(self.run_dir / f"v{self.version}.pt")
        self._apply_weights()

    def _apply_weights(self):
        cfg = self.cfg
        bots = {k: max(0.0, float(v)) for k, v in self.bot_weights.items()}
        total = sum(bots.values())
        live = [i for i, p in enumerate(self.pool) if p is not None]
        share = cfg.self_play if live else 0.0
        if total <= 0:
            bots, share = {}, 1.0
        weights = {k: (1 - share) * v / total for k, v in bots.items()} if total > 0 else {}
        for i in live:
            weights[f"self{i}"] = share / len(live)
        self.env.set_weights(weights)
        self.weights = self.env.weights

    @torch.inference_mode()
    def _external(self, kinds, obs, mask):
        """Moves of the frozen copies: one batched forward pass per copy, sampled from its policy."""
        cols = np.zeros(len(kinds), dtype=np.int64)
        x, m = to_input(obs), torch.from_numpy(mask)
        for kind in np.unique(kinds):
            sel = np.flatnonzero(kinds == kind)
            logits, _ = self.pool[int(kind) - self.env.n_bots](x[sel])
            cols[sel] = sample(masked_logits(logits, m[sel]), self.gen).numpy()
        return cols

    # ---- one update -----------------------------------------------------

    @torch.inference_mode()
    def collect(self):
        cfg, env, net = self.cfg, self.env, self.net
        T, N = cfg.rollout, cfg.n_envs
        g = self.game
        buf = {
            "obs": torch.empty((T, N, *env.obs.shape[1:]), dtype=torch.uint8),
            "mask": torch.empty((T, N, g.cols), dtype=torch.bool),
            "act": torch.empty((T, N), dtype=torch.long),
            "logp": torch.empty((T, N)),
            "val": torch.empty((T, N)),
            "rew": torch.empty((T, N)),
            "done": torch.empty((T, N)),
        }
        net.eval()
        for t in range(T):
            buf["obs"][t].copy_(torch.from_numpy(env.obs))
            buf["mask"][t].copy_(torch.from_numpy(env.mask))
            logits, value = net(buf["obs"][t].float())
            logits = masked_logits(logits, buf["mask"][t])
            act = sample(logits, self.gen)
            buf["act"][t] = act
            buf["logp"][t] = torch.log_softmax(logits, dim=1).gather(1, act[:, None]).squeeze(1)
            buf["val"][t] = value
            env.step(act.numpy(), self._external)
            buf["rew"][t] = torch.from_numpy(env.reward)
            buf["done"][t] = torch.from_numpy(env.ended.astype(np.float32))
            for i in np.flatnonzero(env.ended):
                kind = env.kinds[env.ended_opp[i]]
                self._tally.setdefault(kind, []).append((env.reward[i] + 1) / 2)
        _, last_value = net(to_input(env.obs))
        return buf, last_value

    def advantages(self, buf, last_value):
        cfg = self.cfg
        rew, val, done = buf["rew"], buf["val"], buf["done"]
        adv = torch.zeros_like(rew)
        running = torch.zeros_like(last_value)
        for t in reversed(range(rew.shape[0])):
            next_v = last_value if t == rew.shape[0] - 1 else val[t + 1]
            live = 1.0 - done[t]
            delta = rew[t] + cfg.gamma * next_v * live - val[t]
            running = delta + cfg.gamma * cfg.gae_lambda * live * running
            adv[t] = running
        return adv, adv + val

    def ppo(self, buf, adv, ret):
        cfg, net = self.cfg, self.net
        obs, mask = buf["obs"].flatten(0, 1), buf["mask"].flatten(0, 1)
        act, old_logp = buf["act"].flatten(), buf["logp"].flatten()
        adv, ret = adv.flatten(), ret.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(act)
        stats = {"loss_pi": 0.0, "loss_v": 0.0, "entropy": 0.0, "kl": 0.0, "clipped": 0.0}
        steps = 0
        net.train()
        for _ in range(cfg.epochs):
            perm = torch.randperm(n, generator=self.gen)
            for s in range(0, n, cfg.minibatch):
                i = perm[s:s + cfg.minibatch]
                logits, value = net(obs[i].float())
                logp_all = torch.log_softmax(masked_logits(logits, mask[i]), dim=1)
                logp = logp_all.gather(1, act[i][:, None]).squeeze(1)
                ratio = torch.exp(logp - old_logp[i])
                a = adv[i]
                loss_pi = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
                loss_v = F.mse_loss(value, ret[i])
                entropy = -(logp_all.exp() * logp_all).sum(dim=1).mean()
                loss = loss_pi + cfg.vf_coef * loss_v - cfg.ent_coef * entropy
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    stats["loss_pi"] += loss_pi.item()
                    stats["loss_v"] += loss_v.item()
                    stats["entropy"] += entropy.item()
                    stats["kl"] += (old_logp[i] - logp).mean().item()
                    stats["clipped"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
                steps += 1
        net.eval()
        return {k: v / max(steps, 1) for k, v in stats.items()}

    # ---- the loop -------------------------------------------------------

    def run(self, updates=None, minutes=None, live_plot=False):
        """Train for `updates` more PPO updates, or for `minutes` more minutes (whichever ends first).

        Prints a line every log_every seconds of training; live_plot redraws the graphs in a notebook as it goes.
        """
        cfg = self.cfg
        if updates is None and minutes is None:
            raise ValueError("give updates or minutes")
        display = _LivePlot() if live_plot else None
        end = time.perf_counter() + 60 * minutes if minutes is not None else math.inf
        done = 0
        while (updates is None or done < updates) and time.perf_counter() < end:
            done += 1
            t0 = time.perf_counter()
            buf, last_value = self.collect()
            t1 = time.perf_counter()
            adv, ret = self.advantages(buf, last_value)
            stats = self.ppo(buf, adv, ret)
            t2 = time.perf_counter()
            self.update += 1
            self.samples += cfg.n_envs * cfg.rollout
            self.seconds += t2 - t0
            self._update_scores()
            if cfg.self_play > 0 and self.update % cfg.snapshot_every == 0:
                self.snapshot()
            if cfg.curriculum is not None and self.update % cfg.curriculum_every == 0:
                self.bot_weights = dict(cfg.curriculum({n: self.scores[n] for n in self.bot_names}, self.update))
                self._apply_weights()
            do_eval = bool(cfg.eval_every) and self.seconds >= self._next_eval
            last = (updates is not None and done == updates) or time.perf_counter() >= end
            if self.seconds >= self._next_log or do_eval or last:
                self._next_log = self.seconds + cfg.log_every
                row = {"update": self.update, "samples": self.samples, "seconds": self.seconds,
                       "samples_per_s": cfg.n_envs * cfg.rollout / (t2 - t0),
                       "rollout_s": t1 - t0, "learn_s": t2 - t1, **stats,
                       "train": {k: v for k, v in self.scores.items() if k in self._seen},
                       "weights": dict(self.weights)}
                if do_eval or (last and cfg.eval_every):
                    self._next_eval = self.seconds + cfg.eval_every
                    row["eval"] = evaluate(self.net, self.game, n_openings=cfg.eval_openings, seed=cfg.seed + 1)
                self.history.append(row)
                self._print(row)
                if display:
                    display.update(self.history)
        return self

    def _update_scores(self, rate=0.1):
        """Moving average of the score against each opponent kind, from the training games."""
        for kind, results in self._tally.items():
            if kind not in self._seen:
                self._seen.add(kind)
                self.scores[kind] = float(np.mean(results))
            else:
                self.scores[kind] += (1 - (1 - rate) ** len(results)) * (float(np.mean(results)) - self.scores[kind])
        self._tally = {}

    def _print(self, row):
        bots = {k: v for k, v in row["train"].items() if k in self.bots}
        selfs = [v for k, v in row["train"].items() if k not in self.bots]
        line = (f"update {row['update']:5d} | {row['samples'] / 1e6:6.2f}M samples | {row['seconds']:6.0f}s | "
                f"{row['samples_per_s']:6.0f}/s | entropy {row['entropy']:.2f} | train score "
                + " ".join(f"{k} {v:.2f}" for k, v in bots.items())
                + (f" self {np.mean(selfs):.2f}" if selfs else ""))
        if "eval" in row:
            line += f"\n             eval (greedy, mean {np.mean(list(row['eval'].values())):.3f}): " + \
                    " ".join(f"{k} {v:.2f}" for k, v in row["eval"].items())
        print(line, flush=True)

    def __repr__(self):
        return (f"Trainer({self.game.name}: {self.update} updates, {self.samples / 1e6:.1f}M samples, "
                f"{self.seconds / 60:.1f} minutes of training)")

    def save(self, path):
        torch.save({k: v.detach().cpu() for k, v in self.net.state_dict().items()}, path)


# ---------------------------------------------------------------------------
# Evaluation: greedy games, many at once
# ---------------------------------------------------------------------------

def _policy(net, greedy=True, gen=None):
    @torch.inference_mode()
    def act(obs, mask):
        logits, _ = net(to_input(obs))
        logits = masked_logits(logits, torch.from_numpy(mask))
        return (logits.argmax(1) if greedy else sample(logits, gen)).numpy()
    return act


def play_batch(net, game, opponents, n_openings=16, seed=1, plies=2, threads=None):
    """`net` (greedy) against each opponent, every opening with both colors, all games at once.

    opponents: {name: bot style dict or a network}. Returns {name: (wins, draws, losses)}.
    """
    g = get_game(game)
    bots = {k: v for k, v in opponents.items() if isinstance(v, dict)}
    nets = {k: v for k, v in opponents.items() if not isinstance(v, dict)}
    openings = make_openings(g, n_openings, plies=plies, seed=seed)
    jobs = [(name, op, side) for name in opponents for op in openings for side in (1, 2)]
    env = VecEnv(g, len(jobs), bots=bots, weights={k: 1.0 for k in opponents}, external=list(nets),
                 autoreset=False, threads=threads)
    for i, (name, op, side) in enumerate(jobs):
        env.reset_game(i, op, side, name)
    me = _policy(net)
    others = {env.kinds.index(k): _policy(v) for k, v in nets.items()}

    def external(kinds, obs, mask):
        cols = np.zeros(len(kinds), dtype=np.int64)
        for kind in np.unique(kinds):
            sel = np.flatnonzero(kinds == kind)
            cols[sel] = others[int(kind)](obs[sel], mask[sel])
        return cols

    env.observe(external)
    results = {name: [0, 0, 0] for name in opponents}
    finished = np.zeros(len(jobs), dtype=bool)
    while True:
        for i in np.flatnonzero(env.ended & ~finished):
            r = env.reward[i]
            results[jobs[i][0]][0 if r > 0 else 1 if r == 0 else 2] += 1
            finished[i] = True
        if finished.all():
            break
        env.step(me(env.obs, env.mask), external)
    env.close()
    return {k: tuple(v) for k, v in results.items()}


def evaluate(net, game, opponents=None, n_openings=16, seed=1):
    """Greedy score (win 1, draw 0.5) of `net` against each opponent: {name: score}.

    opponents: a list of bot names, or {name: bot style or network}; default: every bot of the game.
    """
    g = get_game(game)
    if opponents is None:
        opponents = list(BOTS[g.name])
    if not isinstance(opponents, dict):
        opponents = {n: BOTS[g.name][n] for n in opponents}
    res = play_batch(net, g, opponents, n_openings, seed)
    return {k: (w + 0.5 * d) / max(1, w + d + l) for k, (w, d, l) in res.items()}


def tournament(nets, game, bots=None, n_openings=8, seed=7, anchor=None):
    """Round robin of networks {name: net} (greedy) and bots (names; default: all), all games batched.

    Bots do not play each other. Returns a play.Table (Elo, scores, the score matrix).
    """
    g = get_game(game)
    bots = list(BOTS[g.name]) if bots is None else list(bots)
    names = list(nets) + bots
    idx = {n: i for i, n in enumerate(names)}
    wins, draws = np.zeros((len(names),) * 2), np.zeros((len(names),) * 2)
    for a_i, a in enumerate(nets):
        opp = {b: BOTS[g.name][b] for b in bots}
        opp.update({b: nets[b] for b in list(nets)[a_i + 1:]})
        for b, (w, d, l) in play_batch(nets[a], g, opp, n_openings, seed).items():
            i, j = idx[a], idx[b]
            wins[i, j], wins[j, i] = w, l
            draws[i, j] = draws[j, i] = d
    a = None if anchor is None else (names.index(anchor[0]), anchor[1])
    return Table(names, wins, draws, elo_ratings(wins, draws, a))


def load_versions(folder, make_net, count=8):
    """`count` saved versions (v1.pt, v2.pt, ... in folder), evenly spaced and with the newest, as {name: net}."""
    paths = sorted(pathlib.Path(folder).glob("v*.pt"), key=lambda p: int(p.stem[1:]))
    picks = sorted({round(i * (len(paths) - 1) / max(count - 1, 1)) for i in range(count)}) if paths else []
    chosen = [paths[i] for i in picks]
    nets = {}
    for p in chosen:
        net = make_net()
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        nets[p.stem] = net.eval()
    return nets


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot(history, title=None):
    """Four panels: greedy score against each bot, training-game score, PPO statistics, speed."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    if not history:
        return fig
    minutes = np.array([r["seconds"] for r in history]) / 60
    ev = [(m, r["eval"]) for m, r in zip(minutes, history) if "eval" in r]
    if ev:
        names = list(ev[-1][1])
        for n in names:
            ax[0, 0].plot([m for m, e in ev], [e.get(n, np.nan) for m, e in ev], marker=".", label=n)
        ax[0, 0].plot([m for m, e in ev], [np.mean(list(e.values())) for m, e in ev], "k--", lw=2, label="mean")
        ax[0, 0].legend(fontsize=7, ncol=2)
    ax[0, 0].set(title="greedy score against each bot (evaluation)", xlabel="training minutes", ylim=(-0.02, 1.02))
    kinds = sorted({k for r in history for k in r["train"]}, key=lambda k: (k.startswith("self"), k))
    bots = [k for k in kinds if not k.startswith("self")]
    for n in bots:
        ax[0, 1].plot(minutes, [r["train"].get(n, np.nan) for r in history], label=n)
    if len(bots) < len(kinds):
        ax[0, 1].plot(minutes, [np.mean([v for k, v in r["train"].items() if k.startswith("self")] or [np.nan])
                                for r in history], "k--", lw=2, label="past selves")
    ax[0, 1].set(title="score in training games (moving average)", xlabel="training minutes", ylim=(-0.02, 1.02))
    if kinds:
        ax[0, 1].legend(fontsize=7, ncol=2)
    for key in ("entropy", "loss_v", "kl", "clipped"):
        ax[1, 0].plot(minutes, [r[key] for r in history], label=key)
    ax[1, 0].set(title="PPO", xlabel="training minutes", yscale="log")
    ax[1, 0].legend(fontsize=8)
    ax[1, 1].plot(minutes, [r["samples_per_s"] for r in history], label="samples / s")
    ax[1, 1].set(title="speed", xlabel="training minutes", ylabel="samples per second", ylim=(0, None))
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_weights(history):
    """How the opponent weights (curriculum and self-play share) changed during training."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4))
    minutes = np.array([r["seconds"] for r in history]) / 60
    kinds = sorted({k for r in history for k in r["weights"] if not k.startswith("self")})
    stack = [[r["weights"].get(k, 0.0) for r in history] for k in kinds]
    stack.append([sum(v for k, v in r["weights"].items() if k.startswith("self")) for r in history])
    ax.stackplot(minutes, stack, labels=kinds + ["past selves"])
    ax.set(title="share of new games against each opponent", xlabel="training minutes", ylim=(0, 1))
    ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return fig


class _LivePlot:
    """Redraws plot(history) in place in a notebook."""

    def __init__(self):
        from IPython.display import display
        import matplotlib.pyplot as plt
        self.plt = plt
        self.handle = display(None, display_id=True)

    def update(self, history):
        fig = plot(history)
        self.handle.update(fig)
        self.plt.close(fig)
