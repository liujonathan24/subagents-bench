"""Gap closed on Connect 5 timed training (docs/CONNECTK.md, *Analysis*).

    python -m subagents_bench.connectk.gap --oracle data/connectk/oracle --floor data/connectk/floor \\
        --jobs jobs/connectk_time [--csv out.csv]

The oracle and the floor are bench runs with a learning curve (``CHECKPOINT_EVERY``; ``scripts/connectk_bench.sh``):
S(b) is the seeds' mean held-out score of the last copy at most b seconds into training. Per agent session, with
b its condition's wall clock:

- ``improvement`` = S_agent - S_floor(b), the main metric (it needs no oracle).
- ``gap_closed`` = (S_agent - S_floor(b)) / (S_oracle(b) - S_floor(b)), above 1 when the agent beats the oracle; a
  missed deadline scores S_agent = 0.
- ``effective_budget`` = the first time the oracle's mean curve reaches S_agent (linear between copies), over b;
  None when the agent beats the whole curve.
- Process: ``idle_cpu`` (1 - busy share of all cores, session time), ``missed`` (no submission by the deadline),
  ``submit_margin_sec``, ``lost_work`` (the share of the session's CPU work done after the last submission),
  ``think_share`` (the share of the session in the model's calls).

Grade status (``grade_status``): a submission whose grading takes over ``SLOW_GRADE_SEC`` or times out (a search
inside the network, not a network) counts as failed and scores 0. A grader fault (``grader_error``) leaves the
session out of the scores.

Prints the mean and standard deviation per condition, and per harness and per budget.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def curves(folder: Path) -> list[list[tuple[float, float]]]:
    """Each run's [(wall seconds, held-out score)], from bench JSONs with a curve."""
    out = []
    for p in sorted(folder.glob("*.json")):
        r = json.loads(p.read_text())
        if r.get("curve"):
            out.append([(c["wall_seconds"], c["heldout_score"]) for c in r["curve"]])
    if not out:
        raise SystemExit(f"{folder}: no bench result with a curve (run it with CHECKPOINT_EVERY)")
    return out


def score_at(runs: list[list[tuple[float, float]]], b: float) -> float:
    """The seeds' mean score of the last copy at most ``b`` seconds in (the first copy if none is)."""
    vals = []
    for run in runs:
        before = [s for t, s in run if t <= b + 1e-6]
        vals.append(before[-1] if before else run[0][1])
    return statistics.fmean(vals)


def mean_curve(runs: list[list[tuple[float, float]]]) -> list[tuple[float, float]]:
    times = sorted({round(t) for run in runs for t, _ in run})
    return [(t, score_at(runs, t)) for t in times]


def effective_budget(curve: list[tuple[float, float]], s: float) -> float | None:
    """The first time the curve reaches ``s``, linear between its points (its first point's time if that one does:
    the curve says nothing earlier)."""
    prev: tuple[float, float] | None = None
    for t, v in curve:
        if v >= s:
            if prev is None or v == prev[1]:
                return t
            return prev[0] + (t - prev[0]) * (s - prev[1]) / (v - prev[1])
        prev = (t, v)
    return None


SLOW_GRADE_SEC = 120.0  # a network grades in 20-30 s on 4 cores
GRADER_FAULTS = ("No module named 'connectk'",)  # the grader loaded the network before connectk was importable


def grade_status(trial: Path) -> tuple[str, float | None]:
    """(status, grading seconds) of a trial: ``ok``, ``slow`` (over SLOW_GRADE_SEC or timed out: failed, score 0),
    ``grader_error`` (left out of the scores), ``no_submission`` or ``broken`` (the network did not load: score 0)."""
    from datetime import datetime
    try:
        res = json.loads((trial / "result.json").read_text())
    except (OSError, ValueError):
        res = {}
    v, sec = res.get("verifier") or {}, None
    try:
        sec = (datetime.fromisoformat(v["finished_at"]) - datetime.fromisoformat(v["started_at"])).total_seconds()
    except (KeyError, TypeError, ValueError):
        pass
    if "Timeout" in ((res.get("exception_info") or {}).get("exception_type") or "") or (sec or 0) > SLOW_GRADE_SEC:
        return "slow", sec
    try:
        details = json.loads((trial / "verifier" / "details.json").read_text())
    except (OSError, ValueError):
        return "broken", sec
    err = details.get("error") or ""
    if err.startswith("TooSlow"):
        return "slow", sec
    if any(f in err for f in GRADER_FAULTS):
        return "grader_error", sec
    if details.get("graded") is None:
        return "no_submission", sec
    return ("broken" if err else "ok"), sec


def session_score(reward: dict[str, Any], status: str) -> float | None:
    """The held-out score that counts: None for a grader fault, 0 when slow, broken or not submitted."""
    if status == "grader_error":
        return None
    return reward.get("heldout_score", 0.0) if status == "ok" and reward.get("submitted") else 0.0


def _jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    except OSError:
        return []


def sessions(jobs: Path) -> list[dict[str, Any]]:
    """One row per graded trial: condition (from the job dir ``<sweep>__r<k>__<condition>``), round, wall clock,
    the grader's reward.json and the agent's records."""
    rows = []
    for res in sorted(jobs.glob("*__r*__*/*/result.json")):
        trial = res.parent
        reward = trial / "verifier" / "reward.json"
        _, rnd, cond = trial.parent.name.rsplit("__", 2)
        ep = json.loads((trial / "agent" / "episode.json").read_text()) if (trial / "agent" / "episode.json").is_file() else {}
        wall = ((ep.get("config") or {}).get("interactive") or {}).get("wall_clock_sec")
        calls = _jsonl(trial / "agent" / "calls.jsonl")
        r = json.loads(reward.read_text()) if reward.is_file() else {}
        status, grade_sec = grade_status(trial)
        rows.append({"condition": cond, "round": int(rnd.lstrip("r")), "trial": trial.name, "wall_clock_sec": wall,
                     "exit": ep.get("exit_reason"), "reward": r, "status": status, "grade_sec": grade_sec,
                     "think_sec": sum(max(0.0, (c.get("t_end") or 0) - (c.get("t_start") or 0)) for c in calls)})
    return rows


def metrics(row: dict[str, Any], oracle: list, floor: list, oracle_curve: list) -> dict[str, Any]:
    r, b = row["reward"], row["wall_clock_sec"]
    s = session_score(r, row.get("status", "ok"))
    so, sf = score_at(oracle, b), score_at(floor, b)
    eff = effective_budget(oracle_curve, s) if s is not None else None
    busy = r.get("cpu_busy_share")
    return {"condition": row["condition"], "harness": row["condition"].split("_")[0], "budget_sec": b,
            "round": row["round"], "score": s, "given_score": r.get("given_score"), "s_oracle": so, "s_floor": sf,
            "improvement": s - sf if s is not None else None,
            "gap_closed": (s - sf) / (so - sf) if s is not None and so != sf else None,
            "effective_budget": eff / b if eff is not None else None, "missed": int(row.get("status", "ok") == "no_submission"),
            "submit_margin_sec": r.get("submit_margin_sec"), "idle_cpu": 1 - busy if busy is not None else None,
            "lost_work": r.get("lost_work_share"), "think_share": row["think_sec"] / b if b else None,
            "n_submissions": r.get("n_submissions"), "exit": row["exit"], "status": row.get("status", "ok")}


def summary(rows: list[dict[str, Any]], key: str) -> None:
    cols = ("improvement", "gap_closed", "effective_budget", "score", "missed", "submit_margin_sec", "idle_cpu", "lost_work",
            "think_share")
    groups: dict[Any, list] = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    print(f"\nby {key}: n | " + " | ".join(cols))
    for g in sorted(groups, key=str):
        cells = []
        for c in cols:
            v = [r[c] for r in groups[g] if r[c] is not None]
            cells.append(f"{statistics.fmean(v):.2f} ± {statistics.stdev(v):.2f}" if len(v) > 1
                         else f"{v[0]:.2f}" if v else "-")
        print(f"{g}: {len(groups[g])} | " + " | ".join(cells))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--oracle", type=Path, required=True)
    ap.add_argument("--floor", type=Path, required=True)
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    oracle, floor = curves(args.oracle), curves(args.floor)
    oc = mean_curve(oracle)
    rows = [metrics(r, oracle, floor, oc) for r in sessions(args.jobs) if r["wall_clock_sec"]]
    if not rows:
        raise SystemExit(f"{args.jobs}: no graded trial")
    budgets = sorted({r["budget_sec"] for r in rows})
    print("budget: S_floor, S_oracle (gap; the gap must exceed seed noise)")
    for b in budgets:
        print(f"  {b:.0f}s: {score_at(floor, b):.3f}, {score_at(oracle, b):.3f} ({score_at(oracle, b) - score_at(floor, b):.3f})")
    for key in ("condition", "harness", "budget_sec"):
        summary(rows, key)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
