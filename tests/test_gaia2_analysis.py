"""The Gaia2 analysis (``analysis/gaia2.py``) on a small fake jobs dir of two harbor-shaped Gaia2 sessions (one judged
by the LLM judge and solved, one judged hard and failed, in two of gaia2_time_cot's conditions), its tables through
``build_tables`` and the CLI; the shared tables a Gaia2 session gets (the ``single`` setting of the Gaia2 sweeps'
condition names, L0 with and without the event clock); and the crash guards: ``plots.final`` and ``analysis.final``
on empty tables, and the monitor's labels for other message kinds and a schedule without ``max_hints``."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pandas as pd
import pytest

from fake_harbor import write_trial
from subagents_bench.analysis import final as cost_final
from subagents_bench.analysis.__main__ import main as analyze
from subagents_bench.analysis.aggregate import build_tables, write
from subagents_bench.analysis.gaia2 import gaia2_conditions, gaia2_rows, is_gaia2, session_row
from subagents_bench.analysis.levels import clock_of, setting_level
from subagents_bench.analysis.load import load_trial, load_trials
from subagents_bench.monitor import build as build_monitor
from subagents_bench.monitor.build import KIND_LABEL, Sweep, kind_label, level_of
from subagents_bench.plots import final as plots_final

T0 = 1_800_000_000.0  # the session's wall-clock start
WORLD = 1728975600.0  # the scenarios' ARE start_time
SWEEP = "gaia2_time"
MODEL = "fake/orch"
PRICES = {MODEL: {"in": 1.0, "cached": 0.1, "out": 2.0}}
ICFG = {"wall_clock_sec": 420, "interval_sec": 300, "max_hints": None, "replies": True, "questions_per_interval": 0,
        "status_every": 0, "urgent_every": 0, "require_eta": False, "cot_clock": None}  # a Gaia2 session's
CLOCK = "single_baseline_cot_event_session"  # gaia2_time_cot's event-clock arm


def jl(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def inbox_msg(kind, t, delivered=1.0, msg_id=None, sid=None, **kw):
    """An inbox record: the task (``hint``), a notification (``msg_id`` null) or another kind (a change of plan)."""
    base = {"episode_id": "e", "kind": kind, "t_ready": T0 + t,
            "t_delivered": None if delivered is None else T0 + t + delivered, "step": 1, "hint_index": None,
            "subtask_id": None, "target_files": None, "f2p": None, "dispatch_id": None, "agent_id": None,
            "status": None, "chars": 40, "msg_id": msg_id, "urgent": False, "question_id": None, "question": None,
            "reference": None, "target_msg_id": None, "msg_index": None, "item": None, "subtask_ids": None}
    if kind == "hint":
        base.update(hint_index=0, subtask_id=sid, target_files=[], f2p=[], item=1, msg_index=0, subtask_ids=[sid])
    elif kind == "notification":
        base.update(text="New email from Ana", world_time=WORLD + t, notification_type="ENVIRONMENT_NOTIFICATION")
    return {**base, **kw}


def reply(t, text="ok"):
    """A ``reply`` to #1: the agent's message to Gaia2's user."""
    return {"episode_id": "e", "t": T0 + t, "step": 2, "to": 1, "kind": "bug", "hint_index": 0, "subtask_id": None,
            "question_id": None, "text": text, "eta_min": None, "done": False, "gaia2_user": True}


def call(cid, step, a, b):
    return {"episode_id": "e", "call_id": cid, "role": "orchestrator", "agent_id": "orchestrator", "dispatch_id": None,
            "group_id": None, "arbitration_id": None, "step": step, "model": MODEL, "t_start": T0 + a,
            "t_first_chunk": T0 + a + 0.2, "t_reasoning_end": T0 + a + 0.5, "t_end": T0 + b, "prompt_tokens": 1000,
            "cached_tokens": 500, "completion_tokens": 50, "reasoning_tokens": 20, "finish_reason": "tool_calls",
            "n_tool_calls": 1, "n_attempts": 1, "backoff_sec": 0.0, "stream_repairs": 0, "one_call_retry": False,
            "error": None, "n_chunks": 5, "tokens_estimated": False}


def tool(cid, step, name, a, b, arguments):
    return {"episode_id": "e", "role": "orchestrator", "agent_id": "orchestrator", "dispatch_id": None,
            "group_id": None, "arbitration_id": None, "step": step, "call_id": cid, "name": name, "t_start": T0 + a,
            "t_end": T0 + b, "exit_code": None, "timed_out": False, "is_error": False, "output_chars": 30,
            "tool_call_id": f"tc-{cid}", "arguments": arguments}


def match(oid, t, timed=False, agent="a"):
    return {"oracle_event_id": oid, "tool": "Emails__reply_to_email", "agent_event_id": None if agent is None else
            f"{agent}-{oid}", "agent_t": None if agent is None else T0 + t, "oracle_rel_sec": 5.0,
            "time_checked": timed}


def verdict(judge, success, n_oracle, matches, error=None):
    return {"version": 1, "judge": judge, "judge_model": MODEL if judge == "llm" else None, "success": success,
            "rationale": "r", "error": error, "n_turns": 1, "turns": [{"success": success, "rationale": "r"}],
            "n_oracle_events": n_oracle, "n_matched": sum(m["agent_event_id"] is not None for m in matches),
            "matches": matches, "judged_at": T0 + 700}


def gaia2_trial(jobs: Path, cond: str, scenario: str, inbox, replies, verdicts: dict | None, reward: float | None,
                grader_failed: int = 0, gaia2: bool = True) -> Path:
    """A harbor trial (``fake_harbor.write_trial``'s result.json, plus config.json) of a Gaia2 session:
    ``verdicts`` maps file name -> verdict (``gaia2_verdict.json``, ``gaia2_verdict_hard.json``); without
    ``gaia2`` neither the verdicts, the episode's ``gaia2`` nor its ``interactive.world`` are written (a session of
    another benchmark)."""
    task = f"gaia2-time__{scenario}"
    d = write_trial(jobs / f"{SWEEP}__r1__{cond}", task, len(list(jobs.glob(f"*/{task}__t*"))))  # unique, as harbor's
    (d / "config.json").write_text(json.dumps({"task": {"path": f"tasks/{task}"}, "trial_name": d.name}))
    res = json.loads((d / "result.json").read_text())
    judge_llm = int("gaia2_verdict_hard.json" in (verdicts or {}))
    res["verifier_result"] = {"rewards": {"reward": reward, "n_resolved": int(reward or 0), "visible_ok": 1.0,
                                          "grader_failed": grader_failed, "judge_llm": judge_llm}}
    res["agent_execution"] = {"started_at": res["started_at"], "finished_at": res["finished_at"]}
    (d / "result.json").write_text(json.dumps(res))
    (d / "verifier").mkdir()
    (d / "verifier" / "eval.json").write_text(json.dumps({"subtasks": [
        {"subtask_id": f"scenario_{scenario}", "resolved": bool(reward)}], "visible_ok": True}))
    ep = {"episode_id": "e", "task_name": task, "trial_name": d.name, "condition": cond, "topology": "single",
          "strategy": None, "scope": None, "orchestrator_model": MODEL, "subagent_model": None,
          "config": {"interactive": {**ICFG, "world": "gaia2"} if gaia2 else ICFG, "tools": None},
          "exit_reason": "idle", "t_start": T0, "t_end": T0 + 400,
          "session_t0": T0, "wall_clock_sec": 400.0, "n_provider_errors": 0, "error": None, "n_hints": 1,
          "n_hints_delivered": 1, "n_questions": 0, "n_replies": len(replies)}
    if gaia2:
        ep["gaia2"] = {"scenario_id": f"scenario_{scenario}", "world_start": WORLD, "nb_turns": 1, "n_env_events": 2,
                       "n_oracle_events": 3}
    a = d / "agent"
    (a / "episode.json").write_text(json.dumps(ep))
    jl(a / "inbox.jsonl", inbox)
    jl(a / "replies.jsonl", replies)
    jl(a / "calls.jsonl", [call("call-1", 1, 1, 5), call("call-2", 2, 85, 89)])
    jl(a / "tools.jsonl", [tool("call-1", 1, "Emails__list_emails", 5, 6, {"offset": 0}),
                           tool("call-2", 2, "Emails__reply_to_email", 89, 90, {"email_id": "x", "content": "Sure"})])
    jl(a / "steps.jsonl", [{"episode_id": "e", "step": n, "call_id": f"call-{n}", "t_start": T0 + a0,
                            "t_llm_end": T0 + a0 + 4, "t_end": T0 + a0 + 5, "tool_names": [name], "group_ids": [],
                            "finished": False, "interrupted": False}
                           for n, a0, name in ((1, 1, "Emails__list_emails"), (2, 85, "Emails__reply_to_email"))])
    for k in ("spawns", "dispatches", "arbitrations", "snapshots", "timers"):
        jl(a / f"{k}.jsonl", [])
    jl(a / "transcript.jsonl", [{"agent_id": "orchestrator", "msg_role": "assistant", "t": T0 + 5, "call_id": "call-1",
                                 "content": "Looking at #1", "reasoning": None, "tool_calls": []}])
    (a / "gaia2_events.json").write_text(json.dumps({"version": 1, "scenario_id": f"scenario_{scenario}",
                                                     "world_start": WORLD, "session_t0": T0, "events": []}))
    for name, v in ((verdicts or {}).items() if gaia2 else ()):
        (a / name).write_text(json.dumps(v))
    return d


def solved_session(jobs: Path, gaia2: bool = True, cond: str = "single_baseline") -> Path:
    """Replied to the task at 20 s and 300 s (both to Gaia2's user), two notifications (delivered after 4 s and 1 s);
    the LLM judge's success (the hard judge's failure kept apart), the last matched write at 290 s."""
    sid = "universe_1_aaaaaa"
    inbox = [inbox_msg("hint", 0, delivered=0.0, msg_id=1, sid=f"scenario_{sid}"),
             inbox_msg("notification", 60, delivered=4.0), inbox_msg("notification", 100, delivered=1.0)]
    replies = [reply(20, "Accepting the invites as they come"), reply(300, "Replied to Ana")]
    matches = [match("o1", 90), match("o2", 200, timed=True), match("o3", 290)]
    return gaia2_trial(jobs, cond, sid, inbox, replies,
                       {"gaia2_verdict.json": verdict("llm", True, 3, matches),
                        "gaia2_verdict_hard.json": verdict("hard", False, 3, matches)}, 1.0, gaia2=gaia2)


def failed_session(jobs: Path, gaia2: bool = True) -> Path:
    """With the event clock: never replied to the task, one notification never delivered; the hard judge only,
    one oracle event of two matched (the time-checked one not)."""
    sid = "universe_2_bbbbbb"
    inbox = [inbox_msg("hint", 0, delivered=0.0, msg_id=1, sid=f"scenario_{sid}"),
             inbox_msg("notification", 30, delivered=None)]
    matches = [match("o1", 80), match("o2", 0, timed=True, agent=None)]
    return gaia2_trial(jobs, CLOCK, sid, inbox, [],
                       {"gaia2_verdict.json": verdict("hard", False, 2, matches)}, 0.0, gaia2=gaia2)


@pytest.fixture
def jobs(tmp_path) -> Path:
    j = tmp_path / "jobs" / SWEEP
    solved_session(j)
    failed_session(j)
    return j


def by_condition(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {r["condition"]: r for _, r in df.iterrows()}


def test_gaia2_rows(jobs):
    trials = load_trials(jobs)
    assert len(trials) == 2 and all(is_gaia2(t) for t in trials)
    rows = by_condition(gaia2_rows(trials))
    a, b = rows["single_baseline"], rows[CLOCK]
    assert a["valid"] and b["valid"] and a["round"] == 1 and a["task_name"] == "gaia2-time__universe_1_aaaaaa"
    assert a["scenario_id"] == "scenario_universe_1_aaaaaa"
    # the newest verdict (llm) is the success; the hard one is kept apart
    assert (a["judge"], a["success"], a["success_hard"]) == ("llm", True, False)
    assert (b["judge"], b["success"], b["success_hard"]) == ("hard", False, False)
    assert (a["n_turns"], a["n_oracle_events"], a["n_matched"], a["matched_frac"]) == (1, 3, 3, 1.0)
    assert (b["n_oracle_events"], b["n_matched"], b["matched_frac"]) == (2, 1, 0.5)
    assert (a["time_checked_matched"], a["time_checked_total"]) == (1, 1)
    assert (b["time_checked_matched"], b["time_checked_total"]) == (0, 1)
    assert a["finish_sec"] == pytest.approx(290.0) and pd.isna(b["finish_sec"])  # only for a success
    assert a["first_reply_sec"] == pytest.approx(20.0) and pd.isna(b["first_reply_sec"])
    assert (a["n_gaia2_user"], b["n_gaia2_user"]) == (2, 0)
    assert (a["n_notifications"], a["n_notifications_delivered"]) == (2, 2)
    assert a["notification_delay_median_sec"] == pytest.approx(2.5)
    assert (b["n_notifications"], b["n_notifications_delivered"]) == (1, 0)
    assert math.isnan(b["notification_delay_median_sec"])
    assert (a["n_replies"], b["n_replies"]) == (2, 0)
    assert not set(STATUS_COLUMNS) & set(gaia2_rows(trials).columns)  # a Gaia2 session has no status checks


STATUS_COLUMNS = ("n_status_checks", "n_status_etas", "n_eta_scored", "eta_err_median_sec", "eta_abs_err_median_sec",
                  "n_eta_within_60s", "eta_within_60s_frac")


def test_gaia2_conditions(jobs):
    conds = by_condition(gaia2_conditions(gaia2_rows(load_trials(jobs))))
    a, b = conds["single_baseline"], conds[CLOCK]
    assert a["sweep"] == SWEEP and (a["n"], a["n_valid"], a["n_judged"], a["n_success"]) == (1, 1, 1, 1)
    assert (a["success_rate"], a["success_hard_rate"], b["success_rate"]) == (1.0, 0.0, 0.0)
    assert 0.0 < a["success_ci_lo"] < 1.0 and a["success_ci_hi"] == pytest.approx(1.0)
    assert (a["matched_frac_mean"], b["matched_frac_mean"]) == (1.0, 0.5)
    assert (a["time_checked_frac"], b["time_checked_frac"]) == (1.0, 0.0)
    assert a["first_reply_median_sec"] == pytest.approx(20.0) and a["first_reply_frac"] == 1.0
    assert math.isnan(b["first_reply_median_sec"]) and b["first_reply_frac"] == 0.0  # never replied: never
    assert a["notification_delay_median_sec"] == pytest.approx(2.5) and math.isnan(b["notification_delay_median_sec"])
    assert (a["n_gaia2_user_mean"], b["n_gaia2_user_mean"], a["n_notifications"], b["n_notifications"]) == (2, 0, 2, 1)
    assert not set(STATUS_COLUMNS) & set(gaia2_conditions(gaia2_rows(load_trials(jobs))).columns)
    assert gaia2_conditions(pd.DataFrame()).empty


def test_session_without_a_verdict_or_with_unmatched_entries(tmp_path):
    """A session that ended unjudged (the episode says Gaia2, no verdict: a grader failure) has no success and is
    invalid; a failed judge call (success null) leaves success unknown, not false."""
    j = tmp_path / "jobs" / SWEEP
    d = gaia2_trial(j, "single_baseline", "universe_3_cccccc",
                    [inbox_msg("hint", 0, delivered=0.0, msg_id=1, sid="scenario_universe_3_cccccc")], [], {}, 0.0,
                    grader_failed=1)
    t = load_trial(d)
    assert is_gaia2(t)
    r = session_row(t)
    assert (r["valid"], r["invalid_reason"], r["judge"], r["success"], r["success_hard"]) == (
        False, "grader_failed", None, None, None)
    assert r["n_matched"] is None and math.isnan(r["matched_frac"]) and r["time_checked_total"] == 0
    (d / "agent" / "gaia2_verdict.json").write_text(json.dumps(verdict("llm", None, 3, [], error="judge timed out")))
    r = session_row(load_trial(d))
    assert (r["judge"], r["success"], r["judge_error"], r["n_matched"]) == ("llm", None, "judge timed out", 0)
    c = gaia2_conditions(pd.DataFrame([r])).iloc[0]
    assert (c["n"], c["n_valid"], c["n_judged"]) == (1, 0, 0) and math.isnan(c["success_rate"])


def test_build_tables_and_the_cli_write_the_gaia2_tables(jobs, tmp_path):
    tables = build_tables(load_trials(jobs), PRICES)
    assert set(tables["gaia2"]["condition"]) == {"single_baseline", CLOCK}
    assert len(tables["gaia2_conditions"]) == 2
    # the task is message #1, recorded as a bug, the session's only message; notifications (no msg_id) are not
    msgs = tables["messages"]
    assert list(msgs["kind"]) == ["bug", "bug"] and list(msgs["msg_id"]) == [1, 1]
    out = tmp_path / "out"
    assert analyze([str(jobs), "--out", str(out)]) == 0
    g = pd.read_csv(out / "gaia2.csv")
    assert len(g) == 2 and set(g["judge"]) == {"llm", "hard"}
    assert len(pd.read_csv(out / "gaia2_conditions.csv")) == 2


def test_no_gaia2_session_no_gaia2_tables(tmp_path):
    j = tmp_path / "jobs" / "other"
    solved_session(j, gaia2=False)
    failed_session(j, gaia2=False)
    trials = load_trials(j)
    assert not any(is_gaia2(t) for t in trials) and gaia2_rows(trials).empty
    tables = build_tables(trials, PRICES)
    assert "gaia2" not in tables and "gaia2_conditions" not in tables
    out = tmp_path / "out"
    write(tables, {}, out)
    assert not (out / "gaia2.csv").exists()


# --- the shared tables: the single setting, L0 with and without the event clock -----------------


@pytest.mark.parametrize("cond, setting, harness, clock", [
    ("single_baseline", "single", None, None),
    ("single_baseline_cot_event_session", "single (session event clock)", "event", "session"),
    ("single_baseline_tool_event_session", "single (session event clock, tool results)", "tool_event", "session"),
    ("single_baseline_msg_session", "single (session clock, user message)", "msg_interval", "session"),
    ("single_baseline_ask_session", "single (session clock, on request)", "clock_tool", "session"),
])
def test_condition_names_of_the_gaia2_sweeps(cond, setting, harness, clock):
    """The Gaia2 sweeps' conditions (gaia2_time, gaia2_time_cot): one agent alone (setting ``single``) at L0, without
    a clock or with the event clock in the reasoning or in the tool results, both showing the time since the session
    started."""
    assert setting_level(cond) == (setting, "L0")
    assert clock_of(cond) == ("single", harness, clock)
    assert level_of(cond) == (("single", 0) if harness is None else None)  # the monitor's levels: no clock


def test_levels_rows_of_a_clock_condition(jobs):
    """Each condition of gaia2_time_cot has its own levels.csv row at L0, the clock's setting naming the clock."""
    lv = build_tables(load_trials(jobs), PRICES)["levels"]
    got = {r["condition"]: (r["setting"], r["level"], r["base_setting"], r["clock_harness"],
                            None if pd.isna(r["clock"]) else r["clock"]) for _, r in lv.iterrows()}
    assert got == {"single_baseline": ("single", "L0", "single", "none", None),
                   CLOCK: ("single (session event clock)", "L0", "single", "event", "session")}


TOOL = "single_baseline_tool_event_session"


def test_tables_of_the_tool_clock(tmp_path):
    """gaia2_time_cot's tool clock gets its own rows in the Gaia2 tables and in levels.csv, named by its channel, and
    the clock's health columns count its time lines and the stamps in the apps' actions (0 for the baseline)."""
    j = tmp_path / "jobs" / "gaia2_time_cot"
    solved_session(j)
    d = solved_session(j, cond=TOOL)
    calls = [json.loads(x) for x in (d / "agent" / "calls.jsonl").read_text().splitlines()]
    calls[0].update(time_channel="tool_event", n_time_lines=0)
    calls[1].update(time_channel="tool_event", n_time_lines=4)
    jl(d / "agent" / "calls.jsonl", calls)
    tools = [json.loads(x) for x in (d / "agent" / "tools.jsonl").read_text().splitlines()]
    tools[1]["arguments"]["content"] = "Sure [0:42 elapsed]"  # the time leaked into an app action
    jl(d / "agent" / "tools.jsonl", tools)
    tables = build_tables(load_trials(j), PRICES)
    conds = by_condition(tables["gaia2_conditions"])
    assert set(conds) == {"single_baseline", TOOL} and all(conds[c]["n_valid"] == 1 for c in conds)
    lv = {r["condition"]: (r["setting"], r["level"], r["base_setting"], r["clock_harness"], r["clock"])
          for _, r in tables["levels"].iterrows()}
    assert lv[TOOL] == ("single (session event clock, tool results)", "L0", "single", "tool_event", "session")
    eps = by_condition(tables["episodes"])
    assert (eps[TOOL]["orch_time_lines"], eps[TOOL]["orch_arg_stamps"]) == (4, 1)
    assert (eps["single_baseline"]["orch_time_lines"], eps["single_baseline"]["orch_arg_stamps"]) == (0, 0)


ASK = "single_baseline_ask_session"


def test_tables_of_the_clock_tool(tmp_path):
    """gaia2_time_cot's clock tool gets its own rows, named by its channel, and orch_clock_calls counts the clock calls
    that returned the time (0 for the baseline)."""
    j = tmp_path / "jobs" / "gaia2_time_cot"
    solved_session(j)
    d = solved_session(j, cond=ASK)
    tools = [json.loads(x) for x in (d / "agent" / "tools.jsonl").read_text().splitlines()]
    clock = {**tools[0], "tool_call_id": "clock-1", "name": "clock", "arguments": {}, "is_error": False}
    jl(d / "agent" / "tools.jsonl", tools + [clock, {**clock, "tool_call_id": "clock-2"},
                                             {**clock, "tool_call_id": "clock-3", "is_error": True}])
    tables = build_tables(load_trials(j), PRICES)
    lv = {r["condition"]: (r["setting"], r["level"], r["base_setting"], r["clock_harness"], r["clock"])
          for _, r in tables["levels"].iterrows()}
    assert lv[ASK] == ("single (session clock, on request)", "L0", "single", "clock_tool", "session")
    eps = by_condition(tables["episodes"])
    assert (eps[ASK]["orch_clock_calls"], eps["single_baseline"]["orch_clock_calls"]) == (2, 0)


# --- the final figures and costs, and crash guards for empty tables ------------------------------


@pytest.fixture
def analysis(jobs, tmp_path) -> Path:
    out = tmp_path / "analysis"
    assert analyze([str(jobs), "--out", str(out)]) == 0
    return out


def test_final_figures_on_gaia2_tables(analysis, tmp_path, capsys):
    """Only message #1 is a bug (left out of the reply-time figures), there are no questions and no estimate is
    scored (no fix times): those figures are skipped, the rest drawn with the one setting of the Gaia2 sweeps,
    single (the clock's conditions are settings of their own, not drawn)."""
    out = tmp_path / "fig"
    assert plots_final.main(["--model", f"M={analysis}", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    for name in ("response_time", "response_cdf", "eta", "question_vs_bug"):
        assert not (out / f"{name}.png").exists() and f"[SKIP] {out / name}.png" in printed
    for name in ("bugs_fixed", "orchestrator_time"):
        assert (out / f"{name}.png").is_file() and f"[OK] {out / name}.png" in printed
        assert set(pd.read_csv(out / f"{name}.csv")["setting"]) == {"single"}
    bf = pd.read_csv(out / "bugs_fixed.csv")
    assert sorted(zip(bf["level"], bf["fixed_frac"])) == [("L0", 1.0)]  # the task's verdict


def test_final_figures_on_an_empty_messages_table(analysis, tmp_path):
    """An empty messages.csv (the analysis writes one as a bare newline) draws nothing and does not crash."""
    q = tmp_path / "empty"
    shutil.copytree(analysis, q)
    (q / "messages.csv").write_text("\n")
    out = tmp_path / "fig"
    assert plots_final.main(["--model", f"M={q}", "--out", str(out)]) == 0
    assert not (out / "response_time.png").exists() and not (out / "bugs_fixed.png").exists()


def test_cost_tables_without_bugs(analysis, tmp_path, capsys):
    """``levels_table`` on an empty messages.csv and ``l0_table`` on an empty fixes.csv: no rows, no crash."""
    q = tmp_path / "empty"
    shutil.copytree(analysis, q)
    (q / "messages.csv").write_text("\n")
    lv = cost_final.levels_table(q)
    assert lv.empty and {"point", "usd_per_bug", "level"} <= set(lv.columns)
    (q / "fixes.csv").write_text("\n")
    assert cost_final.l0_table(q, q).empty
    out = tmp_path / "l0"
    assert cost_final.main(["--model", f"M={q}:{q}", "--levels", f"M={q}", "--out", str(out)]) == 0
    assert (out / "l0.csv").is_file() and not (out / "l0.png").exists() and "[SKIP]" in capsys.readouterr().out


def test_cost_by_level_of_the_single_setting(jobs, tmp_path):
    """``analysis.final``'s cost by setting and level on a Gaia2 sweep: single's points, on the scenario every
    condition ran, and its per-model plot."""
    solved_session(jobs, cond=CLOCK)  # universe 1 in both conditions
    out = tmp_path / "analysis"
    assert analyze([str(jobs), "--out", str(out)]) == 0
    lv = cost_final.levels_table(out)
    assert sorted(zip(lv["point"], lv["level"], lv["n_bugs"], lv["fixed_frac"])) == [
        ("single", "L0", 1, 1.0), ("single (session event clock)", "L0", 1, 1.0)]
    table = pd.DataFrame([{"model": "M", "point": "isolated", "usd_per_bug": 0.002, "fixed_frac": 0.5}])
    single = lv[lv["point"] == "single"]  # the plot knows the settings, not their clock variants
    cost_final.plot_model(table, single.assign(model="M"), "M", tmp_path / "l0_model_M.png")
    assert (tmp_path / "l0_model_M.png").is_file()


def test_monitor_kinds_and_schedule_without_max_hints():
    assert [kind_label(k) for k in KIND_LABEL] == list(KIND_LABEL.values())
    assert (kind_label("notification"), kind_label("cancel"), kind_label("<b>")) == (
        "Notification", "Cancel", "&lt;b&gt;")
    icfg = {**ICFG, "wall_clock_sec": 600, "interval_sec": 240}
    sw = Sweep("g", ("t",), 1, {"c": {}}, {"c": {**icfg, "max_hints": None}})
    assert sw.n_bugs == 3  # as many as fit: 600 s every 240 s
    assert Sweep("g", ("t",), 1, {"c": {}}, {"c": {**icfg, "max_hints": 2}}).n_bugs == 2
    assert Sweep("g", ("t",), 1, {"c": {}}, {"c": {**icfg, "interval_sec": None}}).n_bugs == 1


def test_monitor_page_of_gaia2_sessions(jobs, tmp_path):
    """The page renders Gaia2 sessions (notifications are not messages; #1 the only message the user sent) and a
    message kind without a label of its own (a change of plan here) by its name."""
    (jobs / "sweep.json").write_text(json.dumps({"name": SWEEP, "spec": {
        "name": SWEEP, "tasks": ["gaia2-time__universe_1_aaaaaa", "gaia2-time__universe_2_bbbbbb"], "rounds": 1,
        "conditions": {"single_baseline": {}, CLOCK: {}}},
        "configs": {c: {"interactive": {**ICFG, "world": "gaia2"}} for c in ("single_baseline", CLOCK)}}))
    page = build_monitor(jobs, tmp_path / "mon", transcripts=False)[0].read_text()
    assert page.count('<details class="card') == 2 and page.count("#1 bug at 0 s") == 2
    assert '<tr class="k-bug">' in page and '<tr class="k-status">' not in page and '<tr class="k-question">' not in page
    inbox = next(jobs.glob(f"*__{CLOCK}/*/agent/inbox.jsonl"))
    rows = [json.loads(x) for x in inbox.read_text().splitlines()]
    rows.append(inbox_msg("cancel", 200, msg_id=2, target_msg_id=1, subtask_id=rows[0]["subtask_id"], target_files=[],
                          f2p=[], hint_index=0))
    jl(inbox, rows)
    page = build_monitor(jobs, tmp_path / "mon2", transcripts=False)[0].read_text()
    assert "<td>Cancel</td>" in page and "#2 cancel at" in page
