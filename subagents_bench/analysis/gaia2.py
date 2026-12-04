"""Gaia2 sessions (``gaia2.csv``, one row per session) and their conditions (``gaia2_conditions.csv``, one row per
(sweep, condition)).

A trial is a Gaia2 session when its ``agent/`` has ``gaia2_verdict.json`` or its ``episode.json`` has ``gaia2``
(a session that ended before it was judged: no verdict, so no success; its verifier reports a grader failure, which
makes it invalid). Validity is ``validity.invalid_reason``, as for every other table. Times are
wall-clock seconds after the session started (``episode.json`` ``session_t0``, else ``gaia2_events.json``'s, else
the episode's ``t_start``). Per session:

- the trial: ``sweep``, ``job``, ``round``, ``condition``, ``task_name``, ``trial_name``, ``scenario_id``
  (``episode.json``'s ``gaia2``, else the task's subtask), ``valid``, ``invalid_reason`` and ``exit_reason``;
- the verdict: ``gaia2_verdict.json`` is the newest (``judge`` ``llm`` once ``subagents-bench gaia2-judge`` ran,
  else ``hard``; ``judge_model`` its model); ``success`` is its success (None: the judge failed, ``judge_error``),
  ``success_hard`` the hard judge's (``gaia2_verdict_hard.json`` next to an ``llm`` verdict, else the verdict
  itself); ``n_turns``, ``n_oracle_events``, ``n_matched`` and ``matched_frac`` (matched over oracle events) are the
  newest verdict's;
- its ``matches`` (the newest verdict's, else the hard one's): an entry whose ``agent_event_id`` is null is an
  oracle event left unmatched; ``time_checked_total`` the entries whose oracle event has a time window,
  ``time_checked_matched`` those of them matched; ``finish_sec``, only for a success: the latest ``agent_t`` among
  the matched entries, when the agent's last write that the judge needed happened;
- ``first_reply_sec``: the first reply to the task (message #1; ``replies.jsonl`` ``to`` 1), None if never;
  ``n_gaia2_user``: the replies that reached Gaia2's user (``gaia2_user``: every ``reply`` to #1), against
  ``n_replies``, every reply in ``replies.jsonl``;
- ``n_notifications`` (inbox ``kind: "notification"``), ``n_notifications_delivered`` (``t_delivered`` set) and
  ``notification_delay_median_sec`` (median ``t_delivered - t_ready`` of the delivered ones);
- the hurry-up's counts (``interactive.hurry_when_due``; ``episode.json``, None without it): ``n_hurry_messages``
  (the hurry-ups delivered), ``n_hurry_ups`` (the reference actions they hurried) and ``n_hurry_followed`` (those the
  agent then did inside their window).

Per (sweep, condition) (``gaia2_conditions``), over the valid sessions (``n_valid`` of ``n``): ``success_rate``
(``n_success`` of the sessions with a verdict, ``n_judged``) with its Wilson interval (``success_ci_lo``,
``success_ci_hi``), ``success_hard_rate`` (over ``n_judged_hard``), ``matched_frac_mean``, ``time_checked_frac``
(matched over total, summed over sessions), ``first_reply_median_sec`` (a session never replying counts as never:
NaN when that is the median, as ``interactivity._median_censored``) and ``first_reply_frac``,
``n_gaia2_user_mean``, ``n_notifications`` and ``notification_delay_median_sec`` (the median of the sessions'
medians).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .interactivity import _median_censored
from .load import Trial
from .stats import wilson
from .validity import invalid_reason

VERDICT = "gaia2_verdict.json"
VERDICT_HARD = "gaia2_verdict_hard.json"
EVENTS = "gaia2_events.json"
TASK_MSG_ID = 1  # the Gaia2 task is the session's message #1
HURRY_COUNTS = ("n_hurry_messages", "n_hurry_ups", "n_hurry_followed")  # the hurry-up's (episode.json)


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def is_gaia2(t: Trial) -> bool:
    """A Gaia2 session: a verdict in ``agent/``, or an episode that says so."""
    return (t.dir / "agent" / VERDICT).is_file() or isinstance((t.episode or {}).get("gaia2"), dict)


def verdicts(t: Trial) -> tuple[dict | None, dict | None]:
    """(the newest verdict, the hard judge's); either None when missing or unreadable."""
    v = _json(t.dir / "agent" / VERDICT)
    v = v if isinstance(v, dict) else None
    if v is not None and v.get("judge") == "hard":
        return v, v
    hard = _json(t.dir / "agent" / VERDICT_HARD)
    return v, hard if isinstance(hard, dict) else None


def session_t0(t: Trial) -> float | None:
    ep = t.episode or {}
    if ep.get("session_t0") is not None:
        return float(ep["session_t0"])
    ev = _json(t.dir / "agent" / EVENTS)
    if isinstance(ev, dict) and ev.get("session_t0") is not None:
        return float(ev["session_t0"])
    return None if ep.get("t_start") is None else float(ep["t_start"])


def _median(xs: list[float]) -> float:
    return float(np.median(xs)) if xs else math.nan


def _matched(m: dict) -> bool:
    return m.get("agent_event_id") is not None


def _success(v: dict | None) -> bool | None:
    s = (v or {}).get("success")
    return None if s is None else bool(s)


def session_row(t: Trial) -> dict[str, Any]:
    """A Gaia2 session's ``gaia2.csv`` row (module doc)."""
    ep, r = t.episode or {}, t.records
    g2 = ep.get("gaia2") if isinstance(ep.get("gaia2"), dict) else {}
    v, hard = verdicts(t)
    why = invalid_reason(t)
    t0 = session_t0(t)
    success = _success(v)
    matches = [m for m in ((v or {}).get("matches") or (hard or {}).get("matches") or []) if isinstance(m, dict)]
    matched = [m for m in matches if _matched(m)]
    timed = [m for m in matches if m.get("time_checked")]
    ends = [float(m["agent_t"]) for m in matched if m.get("agent_t") is not None]
    finish = max(ends) if success and ends else None
    n_oracle = (v or {}).get("n_oracle_events")
    n_matched = (v or {}).get("n_matched", len(matched) if v is not None else None)
    inbox = [m for m in r.get("inbox", []) if isinstance(m, dict)]
    replies = sorted((x for x in r.get("replies", []) if isinstance(x, dict) and x.get("t") is not None),
                     key=lambda x: x["t"])
    first = next((x["t"] for x in replies if x.get("to") == TASK_MSG_ID), None)
    notes = [m for m in inbox if m.get("kind") == "notification"]
    delays = [m["t_delivered"] - m["t_ready"] for m in notes
              if m.get("t_delivered") is not None and m.get("t_ready") is not None]
    return {
        "sweep": t.sweep, "job": t.dir.parent.name, "round": t.round, "condition": t.condition,
        "task_name": t.task_name, "trial_name": t.dir.name,
        "scenario_id": g2.get("scenario_id") or next((m.get("subtask_id") for m in inbox
                                                      if m.get("msg_id") == TASK_MSG_ID), None),
        "valid": why is None, "invalid_reason": why, "exit_reason": ep.get("exit_reason"),
        "judge": (v or {}).get("judge"), "judge_model": (v or {}).get("judge_model"),
        "judge_error": (v or {}).get("error"), "success": success, "success_hard": _success(hard),
        "n_turns": (v or {}).get("n_turns"), "n_oracle_events": n_oracle, "n_matched": n_matched,
        "matched_frac": n_matched / n_oracle if n_oracle and n_matched is not None else math.nan,
        "time_checked_matched": sum(_matched(m) for m in timed), "time_checked_total": len(timed),
        "finish_sec": None if finish is None or t0 is None else finish - t0,
        "first_reply_sec": None if first is None or t0 is None else first - t0,
        "n_replies": len(replies), "n_gaia2_user": sum(bool(x.get("gaia2_user")) for x in replies),
        "n_notifications": len(notes), "n_notifications_delivered": len(delays),
        "notification_delay_median_sec": _median(delays),
        **{k: ep.get(k) for k in HURRY_COUNTS},
    }


def gaia2_rows(trials: list[Trial]) -> pd.DataFrame:
    """One row per Gaia2 session among ``trials`` (the others are skipped; empty without any)."""
    return pd.DataFrame([session_row(t) for t in trials if is_gaia2(t)])


def _rate(x: pd.Series) -> tuple[int, int, float]:
    """(successes, sessions with a verdict, rate) of a success column (None/NaN: no verdict)."""
    known = x[x.notna()].astype(bool)
    return int(known.sum()), len(known), float(known.mean()) if len(known) else math.nan


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce").astype(float)


def gaia2_conditions(rows: pd.DataFrame) -> pd.DataFrame:
    """Per (sweep, condition) of ``gaia2_rows`` (per condition for rows without a sweep), over the valid sessions
    (module doc); empty without rows."""
    if rows.empty:
        return pd.DataFrame()
    keys = [k for k in ("sweep", "condition") if k in rows]
    out = []
    for key, g in rows.groupby(keys, sort=False, dropna=False):
        v = g[g["valid"].fillna(False).astype(bool)]
        k, n, rate = _rate(v["success"])
        lo, hi = wilson(k, n)
        _, n_hard, hard_rate = _rate(v["success_hard"])
        timed = float(_num(v, "time_checked_total").sum())
        first = _num(v, "first_reply_sec")
        out.append({
            **dict(zip(keys, key if isinstance(key, tuple) else (key,))),
            "n": len(g), "n_valid": len(v), "n_judged": n, "n_success": k, "success_rate": rate,
            "success_ci_lo": lo, "success_ci_hi": hi, "n_judged_hard": n_hard, "success_hard_rate": hard_rate,
            "matched_frac_mean": float(_num(v, "matched_frac").mean()) if len(v) else math.nan,
            "time_checked_frac": float(_num(v, "time_checked_matched").sum()) / timed if timed else math.nan,
            "first_reply_median_sec": _median_censored(first),
            "first_reply_frac": float(first.notna().mean()) if len(v) else math.nan,
            "n_gaia2_user_mean": float(_num(v, "n_gaia2_user").mean()) if len(v) else math.nan,
            "n_notifications": int(_num(v, "n_notifications").sum()),
            "notification_delay_median_sec": _median(list(_num(v, "notification_delay_median_sec").dropna())),
        })
    return pd.DataFrame(out)
