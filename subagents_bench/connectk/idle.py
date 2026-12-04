"""Where the time of each Connect 5 session goes: the model generating, commands running, sleeping, the harness.

    python -m subagents_bench.connectk.idle --jobs jobs/connectk_time --out figures/connectk_time

Splits each session's wall clock, from its start to its end and to the full budget, into exclusive categories:

- ``ttft``     a model call in flight before its first token (queue and prefill)
- ``think``    a model call streaming reasoning
- ``output``   a model call streaming visible text and tool calls
- ``short``    a command's own work (its time minus its foreground ``sleep``) of at most ``LONG_SEC``
- ``compute``  a command's own work over ``LONG_SEC``: the agent blocked on training or evaluation in the foreground
- ``sleep``    a foreground ``sleep N`` inside a ``bash`` command: the agent pausing, as a rule while training runs
               in the background
- ``wait``     an explicit ``wait`` tool call (the reply without a tool call that ends the session is not one)
- ``gap``      none of these: the harness between calls (clock posts, records, tool dispatch)
- ``ended``    after the session ended early, up to the budget

The CPU sampler (``verifier/cpu.log``) gives the share of the cores busy during each category, which tells "idle
while the machine trains" from "idle and the machine idle". Reads the records through ``plots.sessions`` plus
``agent/calls.jsonl`` and ``agent/tools.jsonl``. Writes ``idle.csv`` (one row per session), ``idle_commands.csv``
(one row per command with a foreground sleep or over ``LONG_SEC``), and the figures ``idle`` (the split per session)
and ``idle_cpu`` (CPU busy during each category), each as PDF and PNG.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import statistics
from pathlib import Path
from typing import Any

from .plots import COLOR, CONDITIONS, LABEL, _jsonl, sessions, style

LONG_SEC = 10.0
CATS = ("ttft", "think", "output", "short", "compute", "sleep", "wait", "gap", "ended")
CAT_LABEL = {"ttft": "Model: before first token", "think": "Model: thinking", "output": "Model: text and tool call",
             "short": "Command, up to 10 s", "compute": "Command, over 10 s", "sleep": "Sleep in a command",
             "wait": "Wait tool", "gap": "Harness and gaps", "ended": "Ended early"}
CAT_COLOR = {"ttft": "#CC79A7", "think": "#0072B2", "output": "#56B4E9", "short": "#009E73", "compute": "#E69F00",
             "sleep": "#D55E00", "wait": "#000000", "gap": "#F0E442", "ended": "#DDDDDD"}  # Okabe-Ito
CPU_CATS = ("model", "short", "compute", "sleep", "gap")  # model = ttft + think + output
CPU_LABEL = {"model": "Model call", "short": "Short command", "compute": "Long command", "sleep": "Sleep",
             "gap": "Harness"}
CPU_PLOT = ("model", "short", "compute", "sleep")  # the harness is under a second a session: no estimate

_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?\n\s*\2\s*(?=\n|$)", re.S)
_QUOTED = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"", re.S)
_SPLIT = re.compile(r"(&&|\|\||;|\n|(?<![<>|])&(?!>))")
_SLEEP = re.compile(r"(?<![\w.])sleep\s+(\d+(?:\.\d+)?)\b")


def fg_sleep(cmd: str) -> tuple[float, bool]:
    """(seconds of ``sleep N`` the shell runs in the foreground, whether the first such sleep comes before any
    foreground ``python``). Heredoc bodies and quoted strings are dropped first (code written to files, ``bash -c
    '...' &`` loops), and a segment ended by a single ``&`` runs in the background."""
    text = _QUOTED.sub("''", _HEREDOC.sub("\n", cmd))
    parts = _SPLIT.split(text)
    total, first, py_before = 0.0, None, False
    for i in range(0, len(parts), 2):
        seg, sep = parts[i], parts[i + 1] if i + 1 < len(parts) else ""
        if sep == "&":
            continue
        n = sum(float(m) for m in _SLEEP.findall(seg))
        if n and first is None:
            first = not py_before
        total += n
        py_before = py_before or "python" in seg
    return total, bool(first)


def _cpu_segments(cpu: list[tuple[float, float]], shift: float) -> list[tuple[float, float, float]]:
    """[(start, end, busy share)] in session seconds from the sampler's (midpoint, share): each sample reaches
    halfway to its neighbours."""
    pts = [(t + shift, s) for t, s in cpu]
    out = []
    for i, (t, s) in enumerate(pts):
        lo = (pts[i - 1][0] + t) / 2 if i else t - 0.5
        hi = (t + pts[i + 1][0]) / 2 if i + 1 < len(pts) else t + 0.5
        out.append((lo, hi, s))
    return out


def _cpu_in(segs: list[tuple[float, float, float]], ivs: list[tuple[float, float]]) -> tuple[float, float]:
    """(busy core-share seconds, sampled seconds) over the intervals."""
    busy = covered = 0.0
    for a, b in ivs:
        for lo, hi, s in segs:
            o = min(b, hi) - max(a, lo)
            if o > 0:
                busy, covered = busy + o * s, covered + o
    return busy, covered


def _trial(jobs: Path, job: str) -> Path:
    return next((jobs / job).glob("*/result.json")).parent


def split(jobs: Path, row: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The time split of one session (a row of ``plots.sessions``), and its long or sleeping commands."""
    trial = _trial(jobs, row["job"])
    ep = json.loads((trial / "agent" / "episode.json").read_text())
    h0, end, wall = ep["session_t0"], row["t_end"], row["wall"]
    ivs: dict[str, list[tuple[float, float]]] = {c: [] for c in CATS}
    notes = []

    def add(cat: str, a: float, b: float) -> None:
        a, b = max(0.0, a - h0), min(end, b - h0)
        if b > a:
            ivs[cat].append((a, b))

    for c in _jsonl(trial / "agent" / "calls.jsonl"):
        if not c.get("t_end"):
            notes.append(f"call {c.get('call_id')} has no end")
            continue
        t0, t1 = c["t_start"], c["t_end"]
        tf = c.get("t_first_chunk") or t1
        add("ttft", t0, tf)
        tr = c.get("t_reasoning_end")
        if tr is None and c.get("reasoning_tokens") and c.get("completion_tokens"):  # interrupted: by tokens
            tr = tf + (t1 - tf) * min(1.0, c["reasoning_tokens"] / c["completion_tokens"])
        tr = tf if tr is None else min(max(tr, tf), t1)
        add("think", tf, tr)
        add("output", tr, t1)
    # tools.jsonl cuts long arguments (records.ARG_CHARS); the transcript has each call's full command
    full = {tc["id"]: tc.get("arguments") for m in _jsonl(trial / "agent" / "transcript.jsonl")
            for tc in m.get("tool_calls") or [] if isinstance(tc, dict) and tc.get("id")}
    cmds = []
    for t in _jsonl(trial / "agent" / "tools.jsonl"):
        if t.get("t_end") is None:
            notes.append(f"tool {t.get('name')} has no end")
            continue
        a, b = t["t_start"], t["t_end"]
        dur = b - a
        if t["name"] == "wait":
            if not (t.get("arguments") or {}).get("implicit"):
                add("wait", a, b)
            continue
        args = full.get(t.get("tool_call_id"))
        if not isinstance(args, dict):
            args = t.get("arguments") or {}
            if t["name"] == "bash" and len(args.get("command", "")) >= 2000:
                notes.append(f"command at {a - h0:.0f} s cut in the records")
        cmd = args.get("command", "") if t["name"] == "bash" else ""
        sl, sleep_first = fg_sleep(cmd)
        sl = min(sl, dur)
        own = dur - sl
        cat = "compute" if own > LONG_SEC else "short"
        if sleep_first:
            add("sleep", a, a + sl)
            add(cat, a + sl, b)
        else:
            add(cat, a, b - sl)
            add("sleep", b - sl, b)
        if sl > 0 or dur > LONG_SEC:
            cmds.append({"job": row["job"], "condition": row["condition"], "round": row["round"], "tool": t["name"],
                         "t_start": round(a - h0, 1), "duration": round(dur, 1), "sleep": round(sl, 1),
                         "own": round(own, 1), "kind": "compute" if own > LONG_SEC else "sleep" if sl else "short",
                         "command": " ".join(cmd.split())[:200]})
    # the model and the commands never overlap; check, then the rest of the session is the harness
    busy = sorted(iv for c in CATS for iv in ivs[c])
    overlap = sum(max(0.0, p[1] - q[0]) for p, q in zip(busy, busy[1:]))
    if overlap > 0.5:
        notes.append(f"records overlap by {overlap:.1f} s")
    sec = {c: sum(b - a for a, b in ivs[c]) for c in CATS}
    gaps, last = [], 0.0
    for a, b in busy:
        if a > last:
            gaps.append((last, a))
        last = max(last, b)
    if end > last:
        gaps.append((last, end))
    ivs["gap"] = gaps
    sec["gap"] = sum(b - a for a, b in gaps)
    sec["ended"] = max(0.0, wall - end)

    out: dict[str, Any] = {"job": row["job"], "condition": row["condition"], "round": row["round"],
                           "status": row["status"], "exit": row["exit"], "t_end": round(end, 1), "wall": wall}
    for c in CATS:
        out[f"sec_{c}"] = round(sec[c], 2)
        out[f"pct_budget_{c}"] = round(100 * sec[c] / wall, 2)
        if c != "ended":
            out[f"pct_session_{c}"] = round(100 * sec[c] / end, 2)
    out["sec_model"] = round(sec["ttft"] + sec["think"] + sec["output"], 2)
    out["sec_idle"] = round(sec["compute"] + sec["sleep"] + sec["wait"], 2)
    # CPU: sampler times are on the sandbox clock from its t0; shift them onto the host session clock
    details = trial / "verifier" / "details.json"
    sb_t0 = json.loads(details.read_text()).get("t0") if details.is_file() else None
    segs = _cpu_segments(row["cpu"], sb_t0 - h0) if row["cpu"] and sb_t0 else []
    groups = {"model": ivs["ttft"] + ivs["think"] + ivs["output"], **{c: ivs[c] for c in CPU_CATS[1:]},
              "session": [(0.0, end)]}
    for g, iv in groups.items():
        b, cov = _cpu_in(segs, iv)
        out[f"cpu_{g}"] = round(b / cov, 3) if cov > 0 else None
        out[f"cpu_sec_{g}"] = round(b, 1) if segs else None  # busy share x seconds, to pool across sessions
        out[f"cov_sec_{g}"] = round(cov, 1) if segs else None
    out["cpu_budget"] = round(out["cpu_sec_session"] / wall, 3) if segs else None  # 0 after the end
    if not segs:
        notes.append("no CPU log")
    long = [x for x in cmds if x["kind"] == "compute"]
    sleeps = [x for x in cmds if x["sleep"] > 0]
    out.update({"n_sleep": len(sleeps), "max_sleep": max((x["sleep"] for x in sleeps), default=0),
                "n_long": len(long), "max_long": max((x["own"] for x in long), default=0),
                "n_wait": sum(1 for t in _jsonl(trial / "agent" / "tools.jsonl")
                              if t["name"] == "wait" and not (t.get("arguments") or {}).get("implicit")),
                "notes": "; ".join(notes)})
    return out, cmds


def _ms(vals: list[float]) -> tuple[float, float]:
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return math.nan, math.nan
    return statistics.fmean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0


def _plain_ticks(ax: Any) -> None:
    """Numeric tick labels as plain text, so that usetex sets them in Helvetica and not in math mode."""
    from matplotlib.ticker import FuncFormatter
    for axis in (ax.xaxis, ax.yaxis):
        if not isinstance(axis.get_major_formatter(), FuncFormatter) and axis.get_major_locator().__class__.__name__ \
                != "FixedLocator":
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def fig_split(plt: Any, rows: list[dict[str, Any]], conds: list[str]) -> Any:
    """One stacked bar per session and the condition mean, in minutes, grouped by condition."""
    shown = [c for c in CATS if any(r[f"sec_{c}"] > 0 for r in rows)]
    bars = []  # (label, colour, seconds by category, bold)
    for c in conds:
        rs = sorted((r for r in rows if r["condition"] == c), key=lambda r: r["round"])
        bars.append((f"\\textbf{{{LABEL[c]}, mean}}", COLOR[c], {k: _ms([r[f"sec_{k}"] for r in rs])[0]
                                                                 for k in shown}, True))
        bars += [(f"Round {r['round']}", COLOR[c], {k: r[f"sec_{k}"] for k in shown}, False) for r in rs]
        bars.append(None)
    bars.pop()
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(bars) + 2.5))
    for y, bar in enumerate(bars):
        if bar is None:
            continue
        _, _, sec, bold = bar
        left = 0.0
        for k in shown:
            ax.barh(y, sec[k] / 60, left=left, height=0.8 if bold else 0.7, color=CAT_COLOR[k],
                    edgecolor="black" if bold else "white", linewidth=1.0 if bold else 0.3,
                    label=CAT_LABEL[k] if y == 0 else None)
            left += sec[k] / 60
    ys = [y for y, b in enumerate(bars) if b is not None]
    ax.set_yticks(ys, [bars[y][0] for y in ys], fontsize=16)
    for lab, y in zip(ax.get_yticklabels(), ys):
        lab.set_color(bars[y][1] if bars[y][3] else "black")
    ax.invert_yaxis()
    ax.set_xlim(0, max(r["wall"] for r in rows) / 60)
    ax.set_xlabel("Minutes of the 10-minute session")
    ax.grid(True, linestyle="--", axis="x")
    ax.set_axisbelow(True)
    _plain_ticks(ax)
    ax.legend(fontsize=20, ncol=2, loc="upper center", bbox_to_anchor=(0.4, -0.11))
    ax.set_title("Where the session time goes")
    return fig


def fig_cpu(plt: Any, rows: list[dict[str, Any]], conds: list[str]) -> Any:
    """Share of the cores busy during each category, pooled over the sessions of a condition (bars), and per
    session (points)."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.8 / len(conds)
    for j, c in enumerate(conds):
        rs = [r for r in rows if r["condition"] == c and r["cpu_sec_session"] is not None]
        for i, g in enumerate(CPU_PLOT):
            busy = sum(r[f"cpu_sec_{g}"] for r in rs)
            cov = sum(r[f"cov_sec_{g}"] for r in rs)
            x = i + (j - (len(conds) - 1) / 2) * w
            ax.bar(x, busy / cov if cov else 0, width=w, color=COLOR[c], alpha=0.9,
                   label=LABEL[c] if i == 0 else None)
            pts = [r[f"cpu_{g}"] for r in rs if r[f"cpu_{g}"] is not None and r[f"cov_sec_{g}"] >= 5]
            ax.scatter([x] * len(pts), pts, s=30, color="black", zorder=3, alpha=0.7)
    ax.set_xticks(range(len(CPU_PLOT)), [CPU_LABEL[g] for g in CPU_PLOT], fontsize=16)
    _plain_ticks(ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of cores busy")
    ax.grid(True, linestyle="--", axis="y")
    ax.set_axisbelow(True)
    ax.legend(fontsize=20, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title("CPU busy during each part of the session")
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    base = sessions(args.jobs)
    if not base:
        raise SystemExit(f"{args.jobs}: no trial")
    rows, cmds = [], []
    for r in base:
        row, cs = split(args.jobs, r)
        rows.append(row)
        cmds += cs
    conds = [c for c in CONDITIONS if any(r["condition"] == c for r in rows)]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "idle.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (args.out / "idle_commands.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cmds[0]) if cmds else ["job"])
        w.writeheader()
        w.writerows(cmds)

    plt = style()
    if shutil.which("latex") is None:
        import matplotlib as mpl
        mpl.rcParams["text.usetex"] = False
        print("LaTeX not found: figures drawn without usetex")
    for name, fig in {"idle": fig_split(plt, rows, conds), "idle_cpu": fig_cpu(plt, rows, conds)}.items():
        for ext in ("pdf", "png"):
            fig.savefig(args.out / f"{name}.{ext}", bbox_inches="tight", dpi=150)
        plt.close(fig)

    print(f"{'seconds (% of budget)':28}" + "".join(f"{c:>22}" for c in conds))
    for k in CATS + ("model", "idle"):
        cells = []
        for c in conds:
            m, s = _ms([r[f"sec_{k}"] for r in rows if r["condition"] == c])
            cells.append(f"{m:6.1f} +- {s:5.1f} ({100 * m / 600:4.1f}%)")
        print(f"{k:28}" + "".join(f"{x:>22}" for x in cells))
    for g in CPU_CATS + ("session",):
        cells = []
        for c in conds:
            rs = [r for r in rows if r["condition"] == c and r["cpu_sec_session"] is not None]
            cov = sum(r[f"cov_sec_{g}"] for r in rs)
            cells.append(f"{sum(r[f'cpu_sec_{g}'] for r in rs) / cov:.2f}" if cov else "-")
        print(f"{'cpu busy in ' + g:28}" + "".join(f"{x:>22}" for x in cells))
    for r in rows:
        if r["notes"]:
            print(f"{r['job']}: {r['notes']}")
    print(f"{len(rows)} sessions, {len(cmds)} commands -> {args.out}")


if __name__ == "__main__":
    main()
