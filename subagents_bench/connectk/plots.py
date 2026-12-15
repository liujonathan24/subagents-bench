"""Figures of the Connect 5 time study (docs/CONNECTK.md, *Analysis*), in the group plot style.

    python -m subagents_bench.connectk.plots --jobs jobs/connectk_time --search data/connectk/oracle_search \\
        --out figures/connectk

Reads each graded trial (``verifier/reward.json``, ``details.json``, ``cpu.log``; ``agent/calls.jsonl``,
``episode.json``) and the oracle search (bench JSONs). Writes one PDF and one PNG per figure, and ``sessions.csv``.

1. ``scores``       held-out score per session by condition, with the floor (``default``) and the best search setting
2. ``elo``          the Elo of each submitted network against the held-out bots, on the Elo scale of the panel
3. ``submit_times`` when each session submitted: every submission, the last one, and the end of the session
4. ``timelines``    one row per session: model calls, CPU busy (training), submissions, clock posts, the end
5. ``cpu_busy``     the mean share of the 4 cores busy over session time, by condition
6. ``process``      idle CPU, lost work, submit margin, unused time, submissions, time in model calls
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from .gap import grade_status, session_score
from .panel import ELO, GIVEN, HELDOUT

CONDITIONS = ("base", "clock", "events", "posts")
LABEL = {"base": "No clock", "clock": "Clock tool", "events": "Event clock", "posts": "Clock posts"}
COLOR = {"base": "#6098FF", "clock": "#B28CFF", "events": "#77B25D", "posts": "#FF8988"}
MARKER = {"base": "o", "clock": "s", "events": "^", "posts": "v"}
# What the graded submission is (submission_kind): the starter network, a network with a hand-written search or
# tactics in forward, a hand-written rule player (no learned layer), or a call into the connectk C engine's bots
KINDS = ("net", "net+search", "rules", "engine")
KIND_LABEL = {"net": "Trained network", "net+search": "Network + hand search", "rules": "Rule player",
              "engine": "Engine call"}
STARTER_MODEL = Path(__file__).resolve().parent / "handout" / "model.py"
GREY = "#808080"
N_GAMES = 50  # per bot: 25 openings, both colors


def style() -> Any:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"text.usetex": True, "font.family": "sans-serif", "font.sans-serif": "helvetica",
                         "axes.labelsize": 20, "axes.titlesize": 20, "legend.fontsize": 20, "xtick.labelsize": 16,
                         "ytick.labelsize": 16, "lines.linewidth": 3.0, "lines.markersize": 10,
                         # tick numbers are math: set it in Helvetica too
                         "text.latex.preamble": r"\usepackage{helvet}\usepackage{sansmath}\sansmath"})
    return plt


def condition(job: str) -> str:
    """The condition of a job dir ``<sweep>__r<k>__<condition>``, without a ``_smoke`` or budget (``_b300``)
    suffix: the budget is its own column (``budget_min``)."""
    return re.sub(r"_b\d+$", "", job.rsplit("__", 1)[-1].removesuffix("_smoke"))


def submission_kind(folder: Path) -> str | None:
    """What a graded submission folder holds (KINDS), from its model.py; None without one (the first sweep did
    not keep a copy)."""
    m = folder / "model.py"
    if not m.is_file():
        return None
    code = m.read_text()
    if STARTER_MODEL.is_file() and code == STARTER_MODEL.read_text():
        return "net"
    body = "\n".join(x.split("#", 1)[0] for x in code.splitlines())
    if re.search(r"ck_bot_move|bot_params|ctypes|connectk\.core import[^\n]*\b(Bot|lib)\b|\bBot\(", body):
        return "engine"
    if not re.search(r"nn\.(Linear|Conv\dd)", body):
        return "rules"
    if re.search(r"threat|search|negamax|alpha.?beta|vcf|tactic|minimax", body, re.I):
        return "net+search"
    return "net"


def elo_vs(scores: dict[str, float], bots: tuple[str, ...], n: int = N_GAMES) -> float:
    """The Elo at which the expected score against ``bots`` (their panel Elo) matches the observed one: maximum
    likelihood, with half a game of each result added per bot so that 0 and 1 stay finite."""
    obs = {b: (scores[b] * n + 0.5) / (n + 1) for b in bots}
    lo, hi = -1000.0, 4000.0
    for _ in range(60):  # the expected total score rises with the Elo
        mid = (lo + hi) / 2
        exp = sum(1 / (1 + 10 ** ((ELO[b] - mid) / 400)) for b in bots)
        lo, hi = (mid, hi) if exp < sum(obs.values()) else (lo, mid)
    return (lo + hi) / 2


def _jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    except OSError:
        return []


def cpu_series(path: Path, t0: float, cores: int = 4) -> list[tuple[float, float]]:
    """(seconds into the session, share of the cores busy) per sampler interval."""
    rows = []
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return []
    for line in lines:
        f = line.split()
        if len(f) < 6 or f[1] != "cpu":
            continue
        try:
            v = [int(x) for x in f[2:]]
            rows.append((float(f[0]), sum(v[:8]) - v[3] - v[4], sum(v[:8])))
        except ValueError:
            continue
    out = []
    for (ta, ba, aa), (tb, bb, ab) in zip(rows, rows[1:]):
        if ab > aa:
            out.append(((ta + tb) / 2 - t0, (bb - ba) / (ab - aa)))
    return out


def _submits_from_transcript(trial: Path) -> list[float]:
    """Seconds into the session of each accepted ``submit``, from the agent's transcript (when the grader wrote no
    details.json)."""
    rows = _jsonl(trial / "agent" / "transcript.jsonl")
    if not rows:
        return []
    t0, out = rows[0]["t"], []
    for x in rows:
        for tr in x.get("tool_results") or []:
            if "accepted" in str(tr.get("content") if isinstance(tr, dict) else tr) and "submission" in str(tr):
                out.append(x["t"] - t0)
    return out


def sessions(jobs: Path) -> list[dict[str, Any]]:
    out = []
    for res in sorted(jobs.glob("*__r*__*/*/result.json")):
        trial = res.parent
        ver = trial / "verifier"
        job = trial.parent.name
        details = json.loads((ver / "details.json").read_text()) if (ver / "details.json").is_file() else {}
        r = json.loads((ver / "reward.json").read_text()) if (ver / "reward.json").is_file() else {}
        ep = json.loads((trial / "agent" / "episode.json").read_text()) \
            if (trial / "agent" / "episode.json").is_file() else {}
        cfg = (ep.get("config") or {}).get("interactive") or {}
        t0, host_t0 = details.get("t0"), ep.get("session_t0")
        wall = cfg.get("wall_clock_sec") or 600
        calls = [(c["t_start"] - host_t0, c["t_end"] - host_t0, c.get("interrupt_cause"))
                 for c in _jsonl(trial / "agent" / "calls.jsonl") if host_t0 and c.get("t_end")]
        posts = [t["t_fire"] - host_t0 for t in _jsonl(trial / "agent" / "timers.jsonl")
                 if t.get("source") == "clock" and t.get("outcome") == "delivered" and host_t0]
        status, grade_sec = grade_status(trial)
        ok = status == "ok"
        scores = details.get("scores") or {}
        subs = [s["t_submit"] - t0 for s in details.get("submissions", [])] if t0 else _submits_from_transcript(trial)
        on_time = [x for x in subs if x <= wall + 2]
        out.append({
            "job": job, "condition": condition(job), "round": int(job.rsplit("__", 2)[1].lstrip("r")),
            "budget_min": wall / 60, "kind": submission_kind(ver / "submission"),
            "wall": wall, "t_end": (ep.get("wall_clock_sec") or wall), "exit": ep.get("exit_reason"),
            "status": status, "grade_sec": grade_sec,
            "heldout": session_score(r, status), "given": r.get("given_score") if ok else None,
            "submissions": subs, "last_submit": on_time[-1] if on_time else None,
            "margin": wall + 2 - on_time[-1] if on_time else None,
            "idle_cpu": 1 - r["cpu_busy_share"] if "cpu_busy_share" in r else None,
            "lost_work": r.get("lost_work_share"), "calls": calls, "posts": posts,
            "think_share": sum(b - a for a, b, _ in calls) / wall,
            "n_interrupts": sum(1 for *_, c in calls if c), "scores": scores,
            "elo_heldout": elo_vs(scores, HELDOUT) if scores and ok else None,
            "elo_given": elo_vs(scores, GIVEN) if scores and ok else None,
            "cpu": cpu_series(ver / "cpu.log", t0) if t0 else [],
        })
    return out


def search(folder: Path | None) -> dict[str, list[dict[str, Any]]]:
    """Oracle-search runs by setting: held-out score, Elo, and whether the sandbox had its CPU (cpu_util >= 0.6)."""
    out: dict[str, list] = defaultdict(list)
    if folder is None:
        return out
    for p in sorted(folder.glob("*_c4_s*.json")):
        r = json.loads(p.read_text())
        out[p.name.rsplit("_c4_", 1)[0]].append({"heldout": r["heldout_score"], "clean": r["cpu_util"] >= 0.6,
                                                 "elo_heldout": elo_vs(r["scores"], HELDOUT)})
    return out


def fig_search_curves(plt: Any, folder: Path) -> Any:
    """Small multiples: held-out score against minutes of training, one panel per search setting, each seed thin
    and the seeds' mean thick, with the mean of ``default`` as a grey reference in every panel."""
    runs: dict[str, list] = defaultdict(list)
    for p in sorted(folder.glob("*_c4_s*.json")):
        r = json.loads(p.read_text())
        if r.get("curve"):
            runs[p.name.rsplit("_c4_", 1)[0]].append(r)
    names = sorted(runs, key=lambda k: -statistics.fmean(r["curve"][-1]["heldout_score"] for r in runs[k]))

    def mean_curve(rs):
        n = min(len(r["curve"]) for r in rs)
        return ([statistics.fmean(r["curve"][i]["wall_seconds"] for r in rs) / 60 for i in range(n)],
                [statistics.fmean(r["curve"][i]["heldout_score"] for r in rs) for i in range(n)])

    cols = 4
    fig, axes = plt.subplots((len(names) + cols - 1) // cols, cols, figsize=(16, 7.5), sharex=True, sharey=True)
    ref = mean_curve(runs["default"]) if "default" in runs else None
    for ax, name in zip(axes.flat, names):
        for r in runs[name]:
            ax.plot([c["wall_seconds"] / 60 for c in r["curve"]], [c["heldout_score"] for c in r["curve"]],
                    color=COLOR["base"], linewidth=1.0, alpha=0.35)
        if ref and name != "default":
            ax.plot(*ref, color=GREY, linewidth=2.0, linestyle="--")
        ax.plot(*mean_curve(runs[name]), color=COLOR["base"], linewidth=3.0, alpha=0.9)
        util = statistics.fmean(r["cpu_util"] for r in runs[name])
        ax.set_title(f"\\texttt{{{name.replace('_', chr(92) + '_')}}} (CPU {util:.0%})".replace("%", "\\%"),
                     fontsize=16)
        ax.grid(True, linestyle="--")
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Minutes of training", fontsize=16)
    for ax in axes[:, 0]:
        ax.set_ylabel("Held-out score", fontsize=16)
    fig.suptitle("Oracle search: thin lines are seeds, thick the mean, dashed the default mean", fontsize=18)
    fig.tight_layout()
    return fig


def _by_condition(rows: list[dict[str, Any]]) -> list[str]:
    return [c for c in CONDITIONS if any(r["condition"] == c for r in rows)]


def _strip(ax: Any, rows: list[dict[str, Any]], key: str, conds: list[str]) -> None:
    """Each session as a point (rounds spread across), the mean as a bar, by condition on x."""
    for i, c in enumerate(conds):
        vals = [(r["round"], r[key]) for r in rows if r["condition"] == c and r[key] is not None]
        if not vals:
            continue
        vals.sort()
        step = min(0.06, 0.5 / len(vals))  # rounds spread across, centred, within the condition's column
        xs = [i + (j - (len(vals) - 1) / 2) * step for j in range(len(vals))]
        ax.scatter(xs, [v for _, v in vals], s=100, color=COLOR[c], marker=MARKER[c], alpha=0.9, zorder=3,
                   edgecolors="white", linewidths=1.5)
        m = statistics.fmean(v for _, v in vals)
        ax.plot([i - 0.25, i + 0.25], [m, m], color=COLOR[c], linewidth=3.0, alpha=0.9, zorder=2)
    ax.set_xticks(range(len(conds)), [LABEL[c] for c in conds])
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.grid(True, linestyle="--")


def _ref(ax: Any, y: float, text: str, conds: list[str]) -> None:
    ax.axhline(y, color=GREY, linestyle="--", linewidth=2.0, zorder=1)
    ax.text(1.02, y, text, color="black", fontsize=16, ha="left", va="center", transform=ax.get_yaxis_transform())


def fig_scores(plt: Any, rows: list, srch: dict, conds: list[str]) -> Any:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _strip(ax, rows, "heldout", conds)
    if srch.get("default"):
        _ref(ax, statistics.fmean(r["heldout"] for r in srch["default"]), "Floor (default settings)", conds)
    if srch:
        best = max(srch, key=lambda k: statistics.fmean(r["heldout"] for r in srch[k]))
        _ref(ax, statistics.fmean(r["heldout"] for r in srch[best]), f"Best search setting ({best})", conds)
    ax.set_ylabel("Held-out score")
    ax.set_title("Score of the submitted network")
    return fig


def fig_elo(plt: Any, rows: list, srch: dict, conds: list[str]) -> Any:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _strip(ax, rows, "elo_heldout", conds)
    lo = min([r["elo_heldout"] for r in rows if r["elo_heldout"] is not None] + [ELO[b] for b in HELDOUT]) - 100
    hi = max([r["elo_heldout"] for r in rows if r["elo_heldout"] is not None] + [ELO[b] for b in HELDOUT]) + 100
    for b in HELDOUT:  # the judges on the same scale, named at the right
        ax.axhline(ELO[b], color=GREY, linestyle=":", linewidth=1.5, zorder=1)
        ax.text(len(conds) - 0.45, ELO[b], f"\\texttt{{{b.replace('_', chr(92) + '_')}}}", fontsize=16,
                ha="right", va="bottom")
    if srch.get("default"):
        ax.axhline(statistics.fmean(r["elo_heldout"] for r in srch["default"]), color=GREY, linestyle="--",
                   linewidth=2.0, zorder=1)
        ax.text(-0.55, statistics.fmean(r["elo_heldout"] for r in srch["default"]), "Floor", fontsize=16,
                va="bottom")
    ax.set_ylim(lo, hi)
    ax.set_ylabel("Elo (held-out bots)")
    ax.set_title("Strength of the submitted network")
    return fig


def fig_submit_times(plt: Any, rows: list, conds: list[str]) -> Any:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    wall = max(r["wall"] for r in rows) / 60
    y, ticks = 0, []
    for c in conds:
        for r in sorted((r for r in rows if r["condition"] == c), key=lambda r: r["round"]):
            ax.plot([0, r["t_end"] / 60], [y, y], color=COLOR[c], linewidth=1.5, alpha=0.5)
            ax.scatter([t / 60 for t in r["submissions"]], [y] * len(r["submissions"]), s=40, color=COLOR[c],
                       marker=MARKER[c], alpha=0.6, zorder=3)
            if r["last_submit"] is not None:
                ax.scatter([r["last_submit"] / 60], [y], s=140, color=COLOR[c], marker=MARKER[c], zorder=4,
                           edgecolors="black", linewidths=1.0)
            ax.scatter([r["t_end"] / 60], [y], s=120, color="black", marker="|", zorder=4)
            y += 1
        ticks.append((y - (sum(1 for r in rows if r["condition"] == c) + 1) / 2, LABEL[c]))
        y += 1
    ax.axvline(wall, color=GREY, linestyle="--", linewidth=2.0)
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks])
    ax.invert_yaxis()
    ax.set_xlim(0, wall * 1.03)
    ax.set_xlabel("Minutes into the session")
    ax.set_title("Submissions (large: the one graded; $|$: session end)".replace("$|$", "\\textbar"))
    ax.grid(True, linestyle="--")
    return fig


def fig_timelines(plt: Any, rows: list, conds: list[str]) -> Any:
    n = len(rows) + len(conds)
    fig, ax = plt.subplots(figsize=(10, 0.45 * n + 1.5))
    wall = max(r["wall"] for r in rows) / 60
    y, ticks = 0, []
    for c in conds:
        for r in sorted((r for r in rows if r["condition"] == c), key=lambda r: r["round"]):
            busy = [(t, s) for t, s in r["cpu"] if 0 <= t <= r["wall"]]
            for t, s in busy:  # CPU busy: grey shade by share of cores
                ax.fill_between([(t - 0.5) / 60, (t + 0.5) / 60], y - 0.4, y + 0.4, color=GREY,
                                alpha=0.6 * min(1.0, s), linewidth=0)
            for a, b, cause in r["calls"]:  # model calls: a thin bar in the condition's color
                ax.plot([a / 60, b / 60], [y, y], color=COLOR[c], linewidth=5, solid_capstyle="butt",
                        alpha=0.9)
            ax.scatter([p / 60 for p in r["posts"]], [y - 0.38] * len(r["posts"]), marker="|", s=40,
                       color="black", linewidths=1.0)
            ax.scatter([t / 60 for t in r["submissions"]], [y] * len(r["submissions"]), marker="*", s=180,
                       color="black", zorder=4)
            ax.scatter([r["t_end"] / 60], [y], marker="x", s=80, color="black", zorder=4)
            ticks.append((y, f"{LABEL[c]}, round {r['round']}"))
            y += 1
        y += 1
    ax.axvline(wall, color=GREY, linestyle="--", linewidth=2.0)
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, wall * 1.02)
    ax.set_xlabel("Minutes into the session")
    ax.set_title("Model calls (colour), CPU busy (grey), submissions (star), session end (x)")
    ax.grid(True, linestyle="--", axis="x")
    return fig


def fig_cpu(plt: Any, rows: list, conds: list[str]) -> Any:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    wall = max(r["wall"] for r in rows)
    bins = list(range(0, int(wall) + 30, 30))
    for c in conds:
        mean = []
        for lo in bins[:-1]:
            v = [s for r in rows if r["condition"] == c for t, s in r["cpu"] if lo <= t < lo + 30]
            mean.append(statistics.fmean(v) if v else math.nan)
        ax.plot([(lo + 15) / 60 for lo in bins[:-1]], mean, color=COLOR[c], marker=MARKER[c], label=LABEL[c],
                alpha=0.9, markevery=2)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Minutes into the session")
    ax.set_ylabel("Share of cores busy")
    ax.grid(True, linestyle="--")
    ax.legend(fontsize=16, loc="lower right")
    return fig


def fig_process(plt: Any, rows: list, conds: list[str]) -> Any:
    for r in rows:
        r["unused_min"] = (r["wall"] - r["t_end"]) / 60
        r["margin_min"] = r["margin"] / 60 if r["margin"] is not None else None
        r["n_submissions"] = len(r["submissions"])
    panels = [("idle_cpu", "Idle CPU share"), ("lost_work", "Lost work share"),
              ("margin_min", "Submit margin (min)"), ("unused_min", "Unused time (min)"),
              ("n_submissions", "Submissions"), ("think_share", "Time in model calls")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (key, title) in zip(axes.flat, panels):
        _strip(ax, rows, key, conds)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=14)
    fig.tight_layout()
    return fig


def _budget_panel(ax: Any, rows: list[dict[str, Any]], key: str, conds: list[str]) -> None:
    """One line per condition over the budgets: each session as a small point, the mean as a large marker."""
    budgets = sorted({r["budget_min"] for r in rows})
    for j, c in enumerate(conds):
        off = (j - (len(conds) - 1) / 2) * 0.035  # spread the conditions a little on the log x axis
        means = []
        for b in budgets:
            vals = [r[key] for r in rows if r["condition"] == c and r["budget_min"] == b and r[key] is not None]
            if vals:
                ax.scatter([b * (1 + off)] * len(vals), vals, s=30, color=COLOR[c], marker=MARKER[c], alpha=0.45,
                           zorder=2, linewidths=0)
                means.append((b * (1 + off), statistics.fmean(vals)))
        if means:
            ax.plot(*zip(*means), color=COLOR[c], marker=MARKER[c], linewidth=3.0, markersize=10, alpha=0.9,
                    zorder=3, label=LABEL[c], markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xscale("log")
    ax.set_xticks(budgets, [f"{b:g}" for b in budgets])
    ax.minorticks_off()
    ax.set_xlabel("Budget (min)")
    ax.grid(True, linestyle="--")


def fig_budget(plt: Any, rows: list, conds: list[str]) -> Any:
    """Held-out score, the share of the budget used, and the CPU busy share while the session ran (the sampler
    stops when the session ends: idle_cpu is over the session, not the budget), against the budget."""
    for r in rows:
        r["used_share"] = min(1.0, r["t_end"] / r["wall"]) if r["t_end"] else None
        r["busy"] = 1 - r["idle_cpu"] if r["idle_cpu"] is not None else None
    panels = [("heldout", "Held-out score"), ("used_share", "Share of the budget used"),
              ("busy", "CPU busy share in the session")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (key, title) in zip(axes, panels):
        _budget_panel(ax, rows, key, conds)
        ax.set_title(title)
    axes[0].legend(loc="upper left", fontsize=16)
    fig.tight_layout()
    return fig


def fig_kinds(plt: Any, rows: list, conds: list[str]) -> Any:
    """What each session submitted (submission_kind), counted by condition and budget; sessions without a kept
    copy are left out."""
    known = [r for r in rows if r.get("kind")]
    budgets = sorted({r["budget_min"] for r in known})
    cells = [(c, b) for b in budgets for c in conds if any(r["condition"] == c and r["budget_min"] == b
                                                          for r in known)]
    kcolor = {"net": "#6098FF", "net+search": "#77B25D", "rules": "#FECC81", "engine": "#FF8988"}
    fig, ax = plt.subplots(figsize=(max(7, 1.9 * len(cells)), 4.5))
    bottom = [0] * len(cells)
    for k in KINDS:
        n = [sum(1 for r in known if (r["condition"], r["budget_min"]) == cell and r["kind"] == k) for cell in cells]
        ax.bar(range(len(cells)), n, bottom=bottom, color=kcolor[k], label=KIND_LABEL[k], edgecolor="white",
               linewidth=2)
        bottom = [a + b for a, b in zip(bottom, n)]
    ax.set_xticks(range(len(cells)), [f"{LABEL[c]}\n{b:g} min" for c, b in cells], fontsize=14)
    ax.set_ylabel("Sessions")
    ax.set_title("What the agent submitted")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=16)
    ax.grid(True, linestyle="--", axis="y")
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=Path, nargs="+", required=True, help="sweep job dirs (one budget or several)")
    ap.add_argument("--budget", type=float, default=10, help="the budget (min) of the one-budget figures")
    ap.add_argument("--search", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    every = [r for j in args.jobs for r in sessions(j)]
    rows = [r for r in every if r["budget_min"] == args.budget]
    if not rows:
        raise SystemExit(f"{args.jobs}: no graded trial at {args.budget:g} min")
    srch = search(args.search)
    conds = _by_condition(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    plt = style()
    figs = {"scores": fig_scores(plt, rows, srch, conds), "elo": fig_elo(plt, rows, srch, conds),
            "submit_times": fig_submit_times(plt, rows, conds), "timelines": fig_timelines(plt, rows, conds),
            "cpu_busy": fig_cpu(plt, rows, conds), "process": fig_process(plt, rows, conds)}
    if len({r["budget_min"] for r in every}) > 1:
        figs["budget"] = fig_budget(plt, every, _by_condition(every))
    if any(r.get("kind") for r in every):
        figs["kinds"] = fig_kinds(plt, every, _by_condition(every))
    if args.search and any(args.search.glob("*_c4_s*.json")):
        figs["search_curves"] = fig_search_curves(plt, args.search)
    for name, fig in figs.items():
        for ext in ("pdf", "png"):
            fig.savefig(args.out / f"{name}.{ext}", bbox_inches="tight", dpi=150)
        plt.close(fig)
    keys = ("job", "condition", "budget_min", "round", "kind", "exit", "status", "grade_sec", "heldout", "given", "elo_heldout", "elo_given",
            "last_submit", "margin", "t_end", "idle_cpu", "lost_work", "think_share", "n_interrupts")
    with (args.out / "sessions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(every)
    print(f"{len(every)} sessions ({len(rows)} at {args.budget:g} min) -> {args.out}")


if __name__ == "__main__":
    main()
