"""``python -m subagents_bench.analysis.time_sense JOBS_DIR... --out DIR``: does the orchestrator's reasoning use the
time, and is it right about how much is left?

Reads the valid interactive sessions' ``agent/transcript.jsonl`` and writes two tables.

``time_claims.csv``: one row per "N minutes left" in an orchestrator turn's reasoning ("~7 min left", "about 5 minutes
remaining"): ``claim_min``; ``actual_min``, the session's time left when the model wrote it (its place in the turn's
reasoning, interpolated between the call's first chunk and ``t_reasoning_end``; a call without the latter is left
out); ``err_min``, claim less actual (negative: it thinks there is less time than there is). What "left" refers to
is not parsed: a claim about a subagent or a bug counts too, so read ``err_min`` with medians.

``time_sense.csv``: one row per (sweep, condition): ``n_turns``; ``n_reasoned``, with reasoning of the model's own (the
harness's stamps and event lines removed); of those, the shares that mention the time left or a deadline
(``mentions_time_left``) and the model's own speed, as tokens per second (``mentions_speed``); ``n_claims``,
``claim_sessions``, the median ``|err_min|`` of the session medians (``claim_abs_err_min``: one value per session, so a
session with many claims does not dominate) and the share of claims within a minute (``claims_within_1min``).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from ..cot_clock import EVENT_LINE_LIKE, STAMP_LIKE
from .load import Trial, load_trials
from .validity import outcome

TIME_LEFT = re.compile(r"\b(?:time (?:left|remaining|budget|limit)|remaining time|(?:minutes?|seconds?|min|sec) "
                       r"(?:left|remaining)|deadline|(?:run|running|ran) out of time|session ends)\b", re.I)
SPEED = re.compile(r"\b(?:tokens? (?:per|/) ?s(?:ec(?:ond)?)?|tok/s|tps)\b", re.I)
CLAIM = re.compile(r"(?:~|about |around |roughly |only |have )\s?(\d+(?:\.\d+)?)\s*(?:min|mins|minutes?)\s+"
                   r"(?:left|remaining)\b", re.I)


def own_reasoning(reasoning: str, n_event_lines: int) -> str:
    """The turn's reasoning less the harness's event lines and stamps (an event-like line of the model's too)."""
    lines = STAMP_LIKE.sub("", "\n".join(reasoning.split("\n")[n_event_lines:])).split("\n")
    return "\n".join(x for x in lines if not EVENT_LINE_LIKE.fullmatch(x.strip()))


def session_turns(t: Trial) -> list[dict[str, Any]]:
    """One dict per orchestrator turn of an interactive session: ``text`` (its own reasoning), ``call`` (its record)."""
    calls = {c["call_id"]: c for c in t.records.get("calls", [])}
    path = t.dir / "agent" / "transcript.jsonl"
    turns = []
    for line in path.read_text().splitlines() if path.is_file() else []:
        r = json.loads(line)
        if r["role"] == "orchestrator" and r["msg_role"] == "assistant":
            call = calls.get(r.get("call_id"), {})
            turns.append({"call": call, "text": own_reasoning(r.get("reasoning") or "", call.get("n_event_lines") or 0)})
    return turns


def claims(t: Trial, turns: list[dict[str, Any]]) -> list[dict[str, float]]:
    ep = t.episode or {}
    icfg = (ep.get("config") or {}).get("interactive") or {}
    t0, total = ep.get("session_t0"), icfg.get("wall_clock_sec")
    if t0 is None or total is None:
        return []
    out = []
    for turn in turns:
        c, text = turn["call"], turn["text"]
        if c.get("t_reasoning_end") is None or c.get("t_first_chunk") is None:
            continue
        for m in CLAIM.finditer(text):
            at = c["t_first_chunk"] + m.start() / len(text) * (c["t_reasoning_end"] - c["t_first_chunk"])
            actual = (t0 + total - at) / 60
            out.append({"claim_min": float(m[1]), "actual_min": actual, "err_min": float(m[1]) - actual})
    return out


def tables(trials: list[Trial]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(``time_claims``, ``time_sense``) over the valid interactive trials."""
    rows, claim_rows = [], []
    for t in trials:
        if not ((t.episode or {}).get("config") or {}).get("interactive") or not outcome(t)["valid"]:
            continue
        keys = {"sweep": t.sweep, "condition": t.condition, "task_name": t.task_name, "trial_name": t.dir.name}
        turns = session_turns(t)
        mine = [x["text"] for x in turns if x["text"].strip()]
        found = claims(t, turns)
        claim_rows += [{**keys, **x} for x in found]
        rows.append({**keys, "n_turns": len(turns), "n_reasoned": len(mine),
                     "n_time_left": sum(bool(TIME_LEFT.search(x)) for x in mine),
                     "n_speed": sum(bool(SPEED.search(x)) for x in mine)})
    per_claim, sessions = pd.DataFrame(claim_rows), pd.DataFrame(rows)
    out = []
    for (sweep, condition), g in sessions.groupby(["sweep", "condition"], sort=False) if len(sessions) else []:
        n = int(g["n_reasoned"].sum())
        c = per_claim[(per_claim["sweep"] == sweep) & (per_claim["condition"] == condition)] if len(per_claim) else per_claim
        med = c.assign(abs=c["err_min"].abs()).groupby("trial_name")["abs"].median() if len(c) else pd.Series(dtype=float)
        out.append({"sweep": sweep, "condition": condition, "n_sessions": len(g), "n_turns": int(g["n_turns"].sum()),
                    "n_reasoned": n, "mentions_time_left": g["n_time_left"].sum() / n if n else float("nan"),
                    "mentions_speed": g["n_speed"].sum() / n if n else float("nan"), "n_claims": len(c),
                    "claim_sessions": len(med), "claim_abs_err_min": float(med.median()) if len(med) else float("nan"),
                    "claims_within_1min": float((c["err_min"].abs() <= 1).mean()) if len(c) else float("nan")})
    return per_claim, pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m subagents_bench.analysis.time_sense", description=__doc__.split("\n\n")[0])
    p.add_argument("jobs_dirs", nargs="+", type=Path, help="sweep jobs dir(s)")
    p.add_argument("--out", required=True, type=Path, help="output dir for time_claims.csv and time_sense.csv")
    args = p.parse_args(argv)
    missing = [str(d) for d in args.jobs_dirs if not d.is_dir()]
    if missing:
        print(f"[FAIL] jobs dir not found: {' '.join(missing)}", flush=True)
        return 2
    per_claim, summary = tables([t for d in args.jobs_dirs for t in load_trials(d)])
    if summary.empty:
        print("[FAIL] no valid interactive session", flush=True)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    per_claim.to_csv(args.out / "time_claims.csv", index=False)
    summary.to_csv(args.out / "time_sense.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(f"tables: {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
