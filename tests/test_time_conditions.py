"""The time the harness shows the agent (docs/CONNECTK.md, *Time conditions*): ``interactive.time_notes`` and the
clock posts of ``interactive.time_post_every_sec``, end to end with fake streaming models."""

from __future__ import annotations

import pytest

from fakes import ORCH, Reply, make_config, tc
from subagents_bench.config import ConfigError
from subagents_bench.prompts import hms, interactive_prompt, untimed
from test_timers import orch_calls, timer_session


def all_text(f) -> str:
    return "\n".join(m.content or "" for q in f[ORCH].requests for m in q["messages"]
                     if isinstance(m.content, str)) + "\n".join(
        r.content for q in f[ORCH].requests for m in q["messages"] for r in (m.tool_results or []))


def test_no_time_notes_shows_no_time(tmp_path):
    script = [Reply("", [tc("bash", command="echo hi")]), Reply("", [tc("wait", timeout_sec=0.3)]),
              Reply("", [tc("reply", to=1, text="ok")])] + [Reply("")] * 4
    exit_reason, r, f = timer_session(tmp_path, script, with_timers=None, n_hints=2,
                                      interactive={"time_notes": False})
    text = all_text(f)
    assert "elapsed" not in text and "[waited]" in text and "[waited 0s]" not in text
    assert "Message from the user:\n" in text  # the second message, without its header
    assert "A note after each step" not in f[ORCH].requests[0]["system"]


def test_time_notes_default_keeps_the_note(tmp_path):
    script = [Reply("", [tc("bash", command="echo hi")]), Reply("")]
    _, r, f = timer_session(tmp_path, script, with_timers=None)
    assert " elapsed" in all_text(f) and "A note after each step" in f[ORCH].requests[0]["system"]


def test_clock_post_interrupts_a_long_call_and_keeps_the_partial_turn(tmp_path):
    script = [Reply("Thinking.", [tc("wait")], reasoning="First I tune the learning rate.", latency=3.0),
              Reply("", [tc("reply", to=1, text="ok")]), Reply("")]
    exit_reason, r, f = timer_session(tmp_path, script, with_timers=None,
                                      interactive={"time_post_every_sec": 1, "wall_clock_sec": 3.5})
    first = orch_calls(r)[0]
    assert (first["error"], first["interrupt_cause"]) == ("interrupted", "timer")
    assert first["t_end"] - first["t_start"] < 1.9
    msgs = f[ORCH].requests[1]["messages"]
    assert msgs[1].role == "assistant" and msgs[1].content.endswith("[interrupted]")
    assert "Time: +00:00:01 since the session started." in msgs[-1].content
    assert {t["source"] for t in r["timers"]} == {"clock"}


def test_clock_post_stops_a_tool_call_in_progress_and_keeps_it_as_text(tmp_path):
    script = [Reply("", [tc("bash", command="python train.py --minutes 3")], reasoning="Go.",
                    latency=3.0, tool_at=0.2),
              Reply("", [tc("wait", timeout_sec=5)]), Reply("")]
    exit_reason, r, f = timer_session(tmp_path, script, with_timers=None, n_hints=0,
                                      interactive={"time_post_every_sec": 1, "wall_clock_sec": 3.5})
    first = orch_calls(r)[0]
    assert (first["error"], first["interrupt_cause"]) == ("interrupted", "timer")
    assert first["t_end"] - first["t_start"] < 1.9  # stopped while the tool call streamed, not after 3 s
    assert not any(x["name"] == "bash" for x in r["tools"])  # the stopped call is not run
    kept = f[ORCH].requests[1]["messages"][1]
    assert kept.role == "assistant" and kept.content == (
        'Go.\n\n[tool call not finished, not run: bash {"command": "python train.py --minutes 3"}]'
        '\n\n[interrupted]')


def test_user_timer_still_lets_a_tool_call_finish(tmp_path):
    script = [Reply("", [tc("reply", to=1, text="On it.", eta_min=2)], latency=1.0, tool_at=0.1), Reply("")]
    _, r, _ = timer_session(tmp_path, script, [{"source": "user", "delay_sec": 0.4, "msg_id": 1}],
                            interactive={"time_post_every_sec": 5})
    assert orch_calls(r)[0]["error"] is None


def test_clock_posts_during_a_command_come_as_one_newest(tmp_path):
    script = [Reply("", [tc("bash", command="sleep 2.3")])] + [Reply("", [tc("wait", timeout_sec=5)])] * 4
    exit_reason, r, f = timer_session(tmp_path, script, with_timers=None, n_hints=0,
                                      interactive={"time_post_every_sec": 1, "wall_clock_sec": 4.5,
                                                   "end_when_idle": False})
    after_bash = f[ORCH].requests[1]["messages"][-1].content
    assert after_bash.count("Time: +") == 1 and "Time: +00:00:02 since" in after_bash
    wait = next(x for x in r["tools"] if x["name"] == "wait")
    assert wait["t_end"] - wait["t_start"] < 1.2  # the next post (3 s) ends the wait
    assert "Time: +00:00:03 since" in f[ORCH].requests[2]["messages"][-1].content
    assert exit_reason == "deadline"


def test_clock_posts_do_not_keep_an_idle_session_open(tmp_path):
    exit_reason, r, f = timer_session(tmp_path, [Reply("Done.")], with_timers=None,
                                      interactive={"time_post_every_sec": 5})
    assert exit_reason == "idle" and r["episode"]["wall_clock_sec"] < 2


@pytest.mark.parametrize("p", [0.5, 0, -3, "15", True, float("inf")])
def test_time_post_every_sec_is_checked(p):
    with pytest.raises(ConfigError, match="time_post_every_sec"):
        make_config(interactive={"time_post_every_sec": p})


def test_time_config_defaults_and_checks():
    i = make_config(interactive={}).interactive
    assert (i.time_notes, i.time_post_every_sec) == (True, None)
    with pytest.raises(ConfigError, match="time_notes: expected true or false"):
        make_config(interactive={"time_notes": "no"})
    assert make_config(interactive={"time_post_every_sec": 15}).interactive.time_post_every_sec == 15


def test_hms_and_untimed():
    assert (hms(0), hms(252.9), hms(3725)) == ("00:00:00", "00:04:12", "01:02:05")
    assert untimed("[3:12 elapsed] Message from the user:\nx") == "Message from the user:\nx"
    assert untimed("Time: +00:00:15 since the session started.") == "Time: +00:00:15 since the session started."


def test_prompt_without_time_notes():
    on = interactive_prompt(make_config(interactive={}), "/w")
    off = interactive_prompt(make_config(interactive={"time_notes": False}), "/w")
    assert on.replace("A note after each step shows the time used. ", "") == off


def test_clock_tool_returns_the_minutes_left(tmp_path):
    script = [Reply("", [tc("clock")]), Reply("")]
    _, r, f = timer_session(tmp_path, script, with_timers=None, interactive={"time_notes": False, "clock_tool": True})
    assert "clock" in f[ORCH].requests[0]["tools"]
    out = [x.content for q in f[ORCH].requests for m in q["messages"] for x in (m.tool_results or [])]
    assert any(o.endswith(" minutes remaining.") for o in out)


def test_clock_tool_off_by_default_and_checked():
    assert make_config(interactive={}).interactive.clock_tool is False
    with pytest.raises(ConfigError, match="clock_tool: expected true or false"):
        make_config(interactive={"clock_tool": "yes"})


def test_connectk_prompt_lists_the_clock_tool():
    ck = {"task": "connectk", "time_notes": False, "replies": False, "end_when_idle": True}
    on = interactive_prompt(make_config(topology="single", interactive={**ck, "clock_tool": True}), "/w")
    off = interactive_prompt(make_config(topology="single", interactive=ck), "/w")
    assert "`clock`: show how many minutes" in on and "`clock`" not in off
