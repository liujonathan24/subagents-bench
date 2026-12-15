"""Response timers and reply deadlines: what each timer did, and the share of messages answered in time.

``timers.csv`` has one row per ``timers.jsonl`` record (docs/DATA.md) of an interactive episode:

- ``kind``: the message the timer is about (``bug``, ``question``, ``status``; empty for a timer about none);
- ``fired``: its time came (``t_fire`` <= ``t_end``), whether it was then delivered or not; ``interrupted``: it
  stopped an orchestrator call, ``kept_chars`` of whose partial reply stayed in the conversation;
- ``respond_sec``: from "Respond now." reaching the orchestrator to its first reply to a message in the timer's
  ``cancel_on`` at or after then (the reply the timer asked for); empty if it never came or the timer was not
  delivered, or is about no message.

``deadlines.csv`` has one row per (sweep, condition) of valid sessions with ``interactive.replies``, timers or not,
so a timer condition can be read against its twin without one. The user's first reply counts: a bug's
``user_reply_sec``, else ``reply_sec`` (``requests.py``), from when the message was sent; a message never answered
counts as late.

- ``replied_{10,15,30,60,120}s``: the share of messages answered within that many seconds, over bugs, questions and
  status checks alike, and per kind (``bug_replied_15s``, ``question_replied_15s``, ...);
- ``n_timers``, ``n_fired``, ``n_delivered``, ``n_interrupts`` and ``respond_median_sec`` (over the delivered timers
  about a message; a reply that never came counts as infinitely late, NaN when that is the median), per ``source``:
  ``user_`` or ``self_``.

A bug of a message listing several (``interactive.bundle``) counts once per bug, as in ``messages.csv``.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .interactivity import _median_censored
from .load import Trial

THRESHOLDS = (10, 15, 30, 60, 120)
KINDS = ("bug", "question", "status")
SOURCES = ("user", "self")


def timer_rows(t: Trial, keys: dict[str, Any], valid: bool) -> list[dict[str, Any]]:
    """The ``timers.csv`` rows of a trial (none without timers)."""
    inbox = {x["msg_id"]: "bug" if x["kind"] == "hint" else x["kind"] for x in t.records.get("inbox", [])
             if x.get("msg_id") is not None}
    replies = sorted(t.records.get("replies", []), key=lambda x: x["t"])
    rows = []
    for x in t.records.get("timers", []):
        after = [r["t"] for r in replies if x["outcome"] == "delivered" and r["t"] >= x["t_end"]
                 and r["to"] in x["cancel_on"]]
        rows.append({**keys, "valid": valid, "timer_id": x["timer_id"], "source": x["source"], "msg_id": x["msg_id"],
                     "kind": inbox.get(x["msg_id"]), "outcome": x["outcome"], "delay_sec": x["delay_sec"],
                     "fired": x["t_fire"] <= x["t_end"], "interrupted": x["call_id"] is not None,
                     "kept_chars": x["kept_chars"], "about_message": bool(x["cancel_on"]),
                     "respond_sec": after[0] - x["t_end"] if after else None})
    return rows


def _first_reply(messages: pd.DataFrame) -> pd.Series:
    reply = pd.to_numeric(messages["reply_sec"], errors="coerce")
    if "user_reply_sec" in messages:
        bugs = pd.to_numeric(messages["user_reply_sec"], errors="coerce")
        reply = reply.where(messages["kind"] != "bug", bugs)
    return reply


def deadline_table(messages: pd.DataFrame, timers: pd.DataFrame) -> pd.DataFrame:
    """``deadlines.csv`` (module doc)."""
    if messages.empty:
        return pd.DataFrame()
    m = messages[messages["valid"].astype(bool) & messages["kind"].isin(KINDS)].copy()
    m["_reply"] = _first_reply(m)
    tm = timers[timers["valid"].astype(bool)] if len(timers) else timers
    rows = []
    for (sweep, condition), g in m.groupby(["sweep", "condition"], sort=False):
        row: dict[str, Any] = {"sweep": sweep, "condition": condition, "n_sessions": g[["job", "trial_name"]]
                               .drop_duplicates().shape[0], "n_messages": len(g)}
        row.update({f"replied_{s}s": float((g["_reply"] <= s).mean()) for s in THRESHOLDS})
        for k in KINDS:
            part = g[g["kind"] == k]
            row[f"n_{k}"] = len(part)
            row.update({f"{k}_replied_{s}s": float((part["_reply"] <= s).mean()) if len(part) else float("nan")
                        for s in THRESHOLDS})
        for source in SOURCES:
            x = tm[(tm["sweep"] == sweep) & (tm["condition"] == condition) & (tm["source"] == source)] if len(tm) else tm
            delivered = x[x["outcome"] == "delivered"] if len(x) else x
            about = delivered[delivered["about_message"].astype(bool)] if len(delivered) else delivered
            row.update({f"{source}_n_timers": len(x), f"{source}_n_fired": int(x["fired"].sum()) if len(x) else 0,
                        f"{source}_n_delivered": len(delivered),
                        f"{source}_n_interrupts": int(x["interrupted"].sum()) if len(x) else 0,
                        f"{source}_respond_median_sec": _median_censored(about["respond_sec"]) if len(about)
                        else float("nan")})
        rows.append(row)
    return pd.DataFrame(rows)
