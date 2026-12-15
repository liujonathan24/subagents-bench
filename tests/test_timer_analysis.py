"""The timer and deadline tables (``analysis/timers.py``), the clock comparison leaving timer conditions out, and the
time-sense tables (``analysis/time_sense.py``), on synthetic records."""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from subagents_bench.analysis import time_sense
from subagents_bench.analysis.clocks import arm_of
from subagents_bench.analysis.levels import clock_of
from subagents_bench.analysis.load import load_trial
from subagents_bench.analysis.timers import deadline_table, timer_rows

T0 = 1000.0
KEYS = {"sweep": "s", "job": "j", "round": 1, "condition": "c", "task_name": "t", "trial_name": "x"}


def timer(tid, source, outcome, t_end, msg_id=1, cancel_on=(1,), call=None, t_fire=T0 + 50):
    return {"timer_id": tid, "source": source, "msg_id": msg_id, "cancel_on": list(cancel_on), "t_set": T0,
            "delay_sec": t_fire - T0, "t_fire": t_fire, "outcome": outcome, "t_end": t_end, "call_id": call,
            "kept_chars": 7 if call else None, "step": 1}


class FakeTrial:
    def __init__(self, records):
        self.records = records


def test_timer_rows():
    t = FakeTrial({
        "inbox": [{"msg_id": 1, "kind": "hint"}, {"msg_id": 2, "kind": "question"}],
        "replies": [{"t": T0 + 20, "to": 1}, {"t": T0 + 58, "to": 1}, {"t": T0 + 70, "to": 2}],
        "timers": [timer("timer-1", "user", "delivered", T0 + 51, call="call-3"),  # answered 7 s after "Respond now."
                   timer("timer-2", "user", "cancelled", T0 + 20, msg_id=2, cancel_on=(2,)),
                   timer("timer-3", "self", "delivered", T0 + 51, msg_id=None, cancel_on=())]})
    a, b, c = timer_rows(t, KEYS, True)
    assert (a["kind"], a["outcome"], a["fired"], a["interrupted"], a["kept_chars"]) == ("bug", "delivered", True, True, 7)
    assert a["respond_sec"] == pytest.approx(7)  # the reply at 20 s came before "Respond now.": not its answer
    assert (b["kind"], b["outcome"], b["fired"], b["respond_sec"]) == ("question", "cancelled", False, None)
    assert (c["kind"], c["about_message"], c["respond_sec"]) == (None, False, None)
    assert timer_rows(FakeTrial({}), KEYS, True) == []


def test_deadline_table_with_and_without_timers():
    msgs = pd.DataFrame([
        {**KEYS, "valid": True, "kind": "bug", "reply_sec": 5.0, "user_reply_sec": 45.0},  # the user saw it at 45 s
        {**KEYS, "valid": True, "kind": "bug", "reply_sec": 5.0, "user_reply_sec": None},  # never answered: late
        {**KEYS, "valid": True, "kind": "question", "reply_sec": 10.0, "user_reply_sec": None},
        {**KEYS, "valid": True, "kind": "status", "reply_sec": 100.0, "user_reply_sec": None},
        {**KEYS, "valid": False, "kind": "question", "reply_sec": 1.0, "user_reply_sec": None},  # invalid: left out
        {**KEYS, "valid": True, "kind": "cancel", "reply_sec": 1.0, "user_reply_sec": 1.0},
        {**KEYS, "condition": "d", "valid": True, "kind": "question", "reply_sec": 61.0, "user_reply_sec": None}])
    timers = pd.DataFrame(timer_rows(FakeTrial({
        "replies": [{"t": T0 + 53, "to": 1}], "timers": [
            timer("timer-1", "user", "delivered", T0 + 51, call="call-1"),
            timer("timer-2", "user", "delivered", T0 + 51, msg_id=9, cancel_on=(9,)),  # never answered
            timer("timer-3", "user", "delivered", T0 + 51, msg_id=9, cancel_on=(9,)),
            timer("timer-4", "self", "delivered", T0 + 52)]}), KEYS, True))
    table = deadline_table(msgs, timers).set_index("condition")
    c, d = table.loc["c"], table.loc["d"]
    assert (c["n_messages"], c["n_sessions"], c["n_bug"], c["n_question"], c["n_status"]) == (4, 1, 2, 1, 1)
    assert (c["replied_30s"], c["replied_60s"], c["replied_120s"]) == (0.25, 0.5, 0.75)
    assert (c["bug_replied_60s"], c["question_replied_60s"], c["status_replied_60s"]) == (0.5, 1.0, 0.0)
    assert (c["replied_10s"], c["bug_replied_15s"], c["question_replied_15s"]) == (0.25, 0.0, 1.0)
    assert (c["user_n_timers"], c["user_n_delivered"], c["user_n_interrupts"]) == (3, 3, 1)
    assert math.isnan(c["user_respond_median_sec"])  # 2 of 3 never answered: the median is never
    assert c["self_respond_median_sec"] == pytest.approx(1)
    assert (d["replied_60s"], d["user_n_timers"]) == (0.0, 0) and math.isnan(d["user_respond_median_sec"])
    assert deadline_table(pd.DataFrame(), pd.DataFrame()).empty
    assert deadline_table(msgs, pd.DataFrame())["user_n_timers"].eq(0).all()


def test_the_clock_comparison_leaves_timer_conditions_out():
    batches = {"interval": ("s",)}
    assert arm_of("s", "background_hinted_questions", batches) == ("interval", "background_hinted", "none")
    assert arm_of("s", "background_hinted_cot_session", batches) == ("interval", "background_hinted", "session")
    for cond in ("background_hinted_user_timer", "background_hinted_self_timer", "background_hinted_user_timer_cot_session"):
        assert arm_of("s", cond, batches) is None
    assert clock_of("background_hinted_user_timer_cot_session") == ("background_hinted (user timer)", "interval", "session")


# --- time sense -------------------------------------------------------------------------------------


def test_own_reasoning_drops_the_harness_lines():
    text = "[0:01 elapsed] wait started\n[0:02 elapsed] wait ended\n\nCheck core.py.\n[3:21 elapsed]\nbash ended\nFix it."
    assert time_sense.own_reasoning(text, 2).split() == "Check core.py. Fix it.".split()


def write_trial(jobs, name, texts, wall=1800, t_first=T0 + 600, t_end=T0 + 660):
    d = jobs / "s__r1__c" / name
    agent = d / "agent"
    agent.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    (d / "result.json").write_text(json.dumps({"task_name": "t", "trial_name": name, "exception_info": None,
                                               "verifier_result": {"rewards": {"reward": 0.0}}}))
    (agent / "episode.json").write_text(json.dumps({
        "episode_id": name, "condition": "c", "session_t0": T0, "t_start": T0, "t_end": T0 + wall,
        "exit_reason": "deadline", "n_provider_errors": 0,
        "config": {"interactive": {"wall_clock_sec": wall}}}))
    (agent / "calls.jsonl").write_text("".join(json.dumps(
        {"call_id": f"call-{i}", "role": "orchestrator", "error": None, "t_first_chunk": t_first, "t_reasoning_end": t_end,
         "n_event_lines": 0, "n_provider_errors": 0}) + "\n" for i in range(len(texts))))
    (agent / "transcript.jsonl").write_text("".join(json.dumps(
        {"role": "orchestrator", "msg_role": "assistant", "call_id": f"call-{i}", "reasoning": x}) + "\n"
        for i, x in enumerate(texts)))
    return d


def test_time_claims_and_table(tmp_path, monkeypatch):
    monkeypatch.setattr(time_sense, "outcome", lambda t: {"valid": True})
    write_trial(tmp_path / "jobs", "a", ["~19 min left. Go.", "", "no time words"])
    trials = [load_trial(p) for p in (tmp_path / "jobs" / "s__r1__c").iterdir()]
    per_claim, summary = time_sense.tables(trials)
    # 600 s after the start, 1200 s (20 min) remain at the reasoning's start, 19 at its end
    assert len(per_claim) == 1 and per_claim["claim_min"][0] == 19 and per_claim["actual_min"][0] == pytest.approx(20, abs=0.1)
    assert per_claim["err_min"][0] == pytest.approx(-1, abs=0.1)
    row = summary.iloc[0]
    assert (row["n_turns"], row["n_reasoned"], row["n_claims"], row["claim_sessions"]) == (3, 2, 1, 1)
    assert (row["mentions_time_left"], row["mentions_speed"]) == (0.5, 0.0)
    assert time_sense.SPEED.search("at 40 tokens per second") and not time_sense.SPEED.search("I keep thinking")


def test_time_sense_needs_a_session(tmp_path, capsys):
    (tmp_path / "jobs").mkdir()
    assert time_sense.main([str(tmp_path / "jobs"), "--out", str(tmp_path / "out")]) == 2
    assert time_sense.main([str(tmp_path / "nope"), "--out", str(tmp_path / "out")]) == 2
    assert "[FAIL]" in capsys.readouterr().out


def test_the_prompt_says_when_the_interrupt_comes():
    from subagents_bench.prompts import interactive_prompt
    from fakes import make_config
    base = {"replies": True, "respond_within_sec": 15}
    lead = interactive_prompt(make_config(interactive={**base, "respond_now_lead_sec": 10}), "/w")
    none = interactive_prompt(make_config(interactive={**base, "respond_now_lead_sec": 0}), "/w")
    assert "replied to it shortly before then, whatever" in lead and "replied to it by then, whatever" in none
