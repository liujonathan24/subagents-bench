"""Gaia2 sessions (docs/DESIGN.md, *Gaia2*): the prompts and tools (the scenario's own messages only: no questions,
status checks or timers), the schedule (#1 alone), the config and sweep rules, the verifier's rewards, and a whole
interactive session against a stand-in world with fake models (no ARE needed); then, when ARE and a local copy of the
tasks are there, the real world and judge on one scenario."""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from fakes import ORCH, FakeFactory, Reply, assert_consistent, make_config, tc
from subagents_bench import sweep
from subagents_bench.analysis.levels import clock_of, setting_level
from subagents_bench.config import ConfigError, time_channel
from subagents_bench.environment import AgentStopped
from subagents_bench.gaia2 import due as gaia2_due
from subagents_bench.gaia2 import schedule as gaia2_schedule
from subagents_bench.gaia2.judge import eval_json, rewards
from subagents_bench.gaia2.world import Note
from subagents_bench.harness.gaia2 import session_hints
from subagents_bench.interactive import GAIA2_REPLY_SPEC, GAIA2_WAIT_SPEC, InteractiveOrchestrator
from subagents_bench.llm import ToolSpec
from subagents_bench.prompts import (GAIA2_APPS_CLOCK, GAIA2_NOTE_LINE, HURRY_UP, cot_events_note, cot_stamp, gaia2_interactive_prompt,
                                     gaia2_request_text, time_channel_note)
from subagents_bench.records import EpisodeRecorder
from subagents_bench.tools import ToolOutput

REPO = Path(__file__).resolve().parents[1]
TASKS = REPO.parent / "gaia2-time" / "tasks"  # scripts/get_gaia2.sh's default
WORLD_START = 1728975600.0  # 2024-10-15 07:00 UTC


def gaia2_config(**interactive: Any):
    """A Gaia2 session's config: one agent alone (topology single) with every app tool."""
    i = {"world": "gaia2", "replies": True, "wall_clock_sec": 3.0, "end_when_idle": True, **interactive}
    return make_config(topology="single", interactive=i, budget={"orchestrator_steps": 60})


class FakeWorld:
    """The interface of :class:`~subagents_bench.gaia2.world.Gaia2World` without ARE: two read tools and a write
    tool, notifications at fixed seconds after the start, and what the agents sent to the user."""

    world = "gaia2"

    def __init__(self, notes_at: tuple[float, ...] = (0.3,), task: str = "Accept the invites as they come."):
        self.scenario_id, self.task, self.start_time = "scenario_fake_1", task, WORLD_START
        self.read_tools, self.write_tools = ["Calendar__get_events", "SystemApp__get_current_time"], \
            ["Calendar__accept"]
        self.stop_event = threading.Event()
        self.cv = threading.Condition()
        self.notes: list[Note] = []
        self.listeners: list = []
        self.to_user: list[str] = []
        self.calls: list[tuple[str, dict]] = []
        self.notes_at, self.offset, self.t_stop = notes_at, 0.0, None
        self._timers: list[threading.Timer] = []

    def info(self) -> dict:
        return {"scenario_id": self.scenario_id, "world_start": self.start_time, "nb_turns": 1}

    def tool_names(self, shell_tools):
        if not shell_tools:
            return []
        return self.read_tools + self.write_tools if "edit_file" in shell_tools else list(self.read_tools)

    def specs(self, names):
        return [ToolSpec(n, f"Acts on app {n.split('__')[0]}", {"type": "object", "properties": {}, "required": []})
                for n in names]

    def run(self, name, args):
        if self.stop_event.is_set():
            raise AgentStopped("episode stopped")
        self.calls.append((name, args))
        return ToolOutput(f"{name} ok")

    def send_to_user(self, text):
        self.to_user.append(text)

    def start(self):
        t0 = time.time()
        self.offset = t0 - self.start_time
        for k, at in enumerate(self.notes_at):
            timer = threading.Timer(at, self._note, (k,))
            timer.daemon = True
            timer.start()
            self._timers.append(timer)

    def _note(self, k):
        n = Note(time.time(), time.time() - self.offset, "ENVIRONMENT_NOTIFICATION", f"Calendar: invite {k}")
        with self.cv:
            self.notes.append(n)
            self.cv.notify_all()
        for f in list(self.listeners):
            f()

    def wall(self, w):
        return w + self.offset

    def n_notes(self):
        with self.cv:
            return len(self.notes)

    def notes_after(self, k):
        with self.cv:
            return self.notes[k:]

    def pending(self):
        return self.t_stop is None and len(self.notes) < len(self.notes_at)

    def stop(self):
        self.t_stop = self.t_stop or time.time()
        for t in self._timers:
            t.cancel()


def run_session(tmp_path, cfg, scripts, world=None):
    world = world or FakeWorld()
    hints = session_hints(world)
    f = FakeFactory(scripts)
    rec = EpisodeRecorder(tmp_path / "ep", cfg, task_name="gaia2-time__fake_1")
    exit_reason = InteractiveOrchestrator(cfg, world, rec, "/", hints, f).run("You are the user's assistant.")
    return exit_reason, assert_consistent(tmp_path / "ep"), f, world, hints


# -- prompts ---------------------------------------------------------------------------------------


def test_prompt_speaks_of_apps_and_one_agent():
    text = gaia2_interactive_prompt(gaia2_config())
    assert "container" not in text and "repository" not in text and "bug" not in text
    assert "subagent" not in text.lower() and "spawn" not in text
    assert "## Replying to the user" in text and "The user's request is message #1." in text
    assert "`reply(to, text)` (to: 1)" in text and "only then: not to acknowledge the request" in text
    assert "read and change the user's apps" in text and "`wait`" in text
    assert "until a notification from the apps arrives" in text and "Notifications from the apps (" in text


def test_prompt_and_tools_send_only_the_scenarios_messages():
    """The session sends only the scenario's own messages: the prompt and the tools mention no questions (but that
    the user answers none), status checks, ETAs, done flags, timers or "Respond now."."""
    import re
    text = gaia2_interactive_prompt(gaia2_config())
    assert text.count("The user does not answer questions.") == 1
    rest = text.replace("The user does not answer questions.", "")
    specs = json.dumps([[s.name, s.description, s.parameters] for s in (GAIA2_REPLY_SPEC, GAIA2_WAIT_SPEC)])
    for t in (rest, specs):
        assert not re.search(r"question|status|eta_min|\bdone\b|respond now|set_timer|timer", t, re.I), t
    assert set(GAIA2_REPLY_SPEC.parameters["properties"]) == {"to", "text"}
    assert GAIA2_REPLY_SPEC.parameters["required"] == ["to", "text"]
    assert GAIA2_REPLY_SPEC.parameters["properties"]["to"]["description"] == "The id of the user's message: 1, the request."
    assert GAIA2_WAIT_SPEC.description == "Pause until a notification from the apps arrives, or until timeout_sec passes."


def test_event_clock_note_names_notifications_not_reports():
    note = cot_events_note("session", 0.0, 420, notifications=True)
    assert "each message or notification from the apps reaching you" in note and "subagent" not in note
    assert "subagent report" in cot_events_note("session", 0.0, 420)  # SWE-sweep's unchanged


def test_request_text():
    assert gaia2_request_text(1, "Book a cab at 9.") == "Request #1: Book a cab at 9."


def test_utc_stamps_follow_the_apps_clock():
    t0 = 1_800_000_000.0
    assert cot_stamp("utc", t0 + 192, t0, WORLD_START - t0) == "[07:03:12 UTC]"
    assert cot_stamp("session", t0 + 192, t0, WORLD_START - t0) == "[3:12 elapsed]"


# -- schedule and config ---------------------------------------------------------------------------


def test_schedule_is_the_request_alone():
    got = gaia2_schedule.schedule("scenario_x", "Do it.")
    assert [(h.msg_id, h.kind, h.t_offset, h.text, h.subtask.id, h.items, h.positions) for h in got] == [
        (1, "bug", 0.0, "Do it.", "scenario_x", (got[0].subtask,), (0,))]
    world = FakeWorld(task="Book a cab.")
    assert [(h.msg_id, h.text, h.subtask.id) for h in session_hints(world)] == [(1, "Book a cab.", "scenario_fake_1")]


@pytest.mark.parametrize("over, msg", [
    ({"snapshots": True}, "unset snapshots"), ({"bundle": 2}, "unset bundle"), ({"replies": False}, "set replies"),
    ({"require_eta": True}, "unset require_eta"), ({"world": "mars"}, "interactive.world"),
    ({"notifications": "loud"}, "interactive.notifications"),
])
def test_world_config_errors(over, msg):
    with pytest.raises(ConfigError, match=msg):
        gaia2_config(**over)


@pytest.mark.parametrize("over, key", [
    ({"status_every": 1}, "status_every"), ({"questions_per_interval": 2}, "questions_per_interval"),
    ({"respond_within_sec": 30}, "respond_within_sec"), ({"self_timer": True}, "self_timer"),
    ({"interrupt": True}, "interrupt"),
])
def test_world_refuses_messages_of_ours(over, key):
    """A Gaia2 session sends only the scenario's own messages: no status checks, questions, timers or interrupts."""
    with pytest.raises(ConfigError, match=r"sends only the scenario's own messages \(its task, #1, and the apps' "
                                          rf"notifications\).*: unset {key}$"):
        gaia2_config(**over)
    make_config(topology="single", interactive={"replies": True, **over})  # outside a world, each is allowed


def test_world_is_one_agent_with_every_tool():
    with pytest.raises(ConfigError, match="topology: single"):
        make_config(topology="subagents", interactive={"world": "gaia2", "replies": True})
    with pytest.raises(ConfigError, match="orchestrator_tools"):
        make_config(topology="single", tools={"orchestrator_tools": ["read_file", "list_dir", "search"]},
                    interactive={"world": "gaia2", "replies": True})


# -- the verifier's rewards ------------------------------------------------------------------------


def test_rewards_and_eval():
    assert rewards({"success": True, "judge": "hard"}) == {"reward": 1.0, "n_resolved": 1.0, "visible_ok": 1.0,
                                                           "grader_failed": 0.0, "judge_llm": 0.0}
    assert rewards({"success": False, "judge": "llm"})["judge_llm"] == 1.0
    assert rewards({"success": None, "error": "x"})["grader_failed"] == 1.0 and rewards(None)["reward"] == 0.0
    assert eval_json("scenario_x", {"success": True, "judge": "hard"})["subtasks"] == [
        {"subtask_id": "scenario_x", "resolved": True}]


# -- a session in a stand-in world -----------------------------------------------------------------


def test_session_acts_in_the_apps_and_replies_to_the_user(tmp_path):
    """The agent alone: every app tool, a notification delivered between steps, a reply to #1 (no eta_min or done)
    reaching the world's user, and the session ending idle once nothing is left."""
    cfg = gaia2_config(wall_clock_sec=2.0)

    def orch(system, messages, tools):
        seen = "\n".join(m.content or "" for m in messages if m.role in ("user", "tool"))
        done = {c.name for m in messages if m.role == "assistant" for c in m.tool_calls}
        if "Calendar__get_events" not in done:
            return Reply(tool_calls=[tc("Calendar__get_events")])
        if "Notification from the apps" in seen and "Calendar__accept" not in done:
            return Reply(tool_calls=[tc("Calendar__accept", id="e1"), tc("reply", to=1, text="Accepted the invite.")])
        return Reply(tool_calls=[tc("wait")])

    exit_reason, r, f, world, hints = run_session(tmp_path, cfg, {ORCH: orch})
    assert [h.msg_id for h in hints] == [1]
    assert exit_reason in ("idle", "deadline")
    assert world.to_user == ["Accepted the invite."]
    assert ("Calendar__accept", {"id": "e1"}) in world.calls
    first = f[ORCH].requests[0]
    assert {"Calendar__get_events", "SystemApp__get_current_time", "Calendar__accept", "wait", "reply"} <= \
        set(first["tools"])
    assert not {"bash", "spawn_subagents", "stop_subagents"} & set(first["tools"])
    assert "container" not in first["system"] and "subagent" not in first["system"].lower()
    assert "Request #1: Accept the invites as they come." in first["messages"][0].content
    assert "Respond now." not in json.dumps([m.content for r_ in f[ORCH].requests for m in r_["messages"]])
    notes = [m for m in r["inbox"] if m["kind"] == "notification"]
    assert len(notes) == 1 and notes[0]["text"] == "Calendar: invite 0" and notes[0]["t_delivered"] >= notes[0]["t_ready"]
    task = [m for m in r["inbox"] if m["kind"] == "hint"]
    assert len(task) == 1 and task[0]["subtask_id"] == "scenario_fake_1" and task[0]["msg_id"] == 1
    assert [(x["to"], x["text"], x["eta_min"], x["done"], x["gaia2_user"]) for x in r["replies"]] == [
        (1, "Accepted the invite.", None, False, True)]
    assert [m["kind"] for m in r["inbox"] if m["msg_id"] is not None] == ["hint"]  # #1 alone
    assert r["episode"]["gaia2"]["scenario_id"] == "scenario_fake_1"
    assert world.t_stop is not None  # the session stops the world


def test_text_naming_the_request_does_not_reach_the_user(tmp_path):
    cfg = gaia2_config(wall_clock_sec=1.5)
    script = [Reply(text="About #1: I am on it."), Reply(tool_calls=[tc("wait")])] + \
        [Reply(tool_calls=[tc("wait")]) for _ in range(20)]
    _, r, _, world, _ = run_session(tmp_path, cfg, {ORCH: script}, FakeWorld(notes_at=()))
    assert world.to_user == [] and r["replies"] == []


def test_event_clock_labels_app_tools_in_lowercase():
    from subagents_bench.cot_clock import EVENT_LINE_LIKE
    assert EVENT_LINE_LIKE.fullmatch("calendar__get_events started")
    assert EVENT_LINE_LIKE.fullmatch("[0:12 elapsed] notification received")


# -- the tool clock (docs/DESIGN.md, *Tool clock*) --------------------------------------------------


def tool_clock_script():
    """Two app calls in one reply, then a wait, then waits: the same in both arms."""
    def orch(system, messages, tools):
        n = sum(1 for m in messages if m.role == "assistant")
        if n == 0:
            return Reply(tool_calls=[tc("Calendar__get_events"), tc("SystemApp__get_current_time")])
        return Reply(tool_calls=[tc("wait", timeout_sec=1)])
    return orch


def test_tool_clock_writes_start_and_end_into_every_result(tmp_path):
    """Every tool result, each of parallel calls and wait included, opens with its call's "[m:ss elapsed] <tool>
    started" line and closes with its "ended" line, the times of its tools.jsonl record; the step note stays last, and
    the records count the lines."""
    cfg = gaia2_config(tool_clock=True, wall_clock_sec=2.5)
    _, r, f, _, _ = run_session(tmp_path, cfg, {ORCH: tool_clock_script()}, FakeWorld(notes_at=()))
    t0 = r["episode"]["session_t0"]
    tools = {x["tool_call_id"]: x for x in r["tools"] if x["role"] == "orchestrator"}
    second = f[ORCH].requests[1]["messages"][-1]
    assert second.role == "tool" and len(second.tool_results) == 2
    for k, (res, name) in enumerate(zip(second.tool_results, ("Calendar__get_events", "SystemApp__get_current_time"))):
        x = tools[res.call_id]
        start = f"{cot_stamp('session', x['t_start'], t0)} {name.lower()} started"
        end = f"{cot_stamp('session', x['t_end'], t0)} {name.lower()} ended"
        body = f"{start}\n{name} ok\n{end}"
        assert res.content == body if k == 0 else res.content.startswith(body + "\n\n[")  # the step note last
    third = f[ORCH].requests[2]["messages"][-1]
    lines = third.tool_results[0].content.split("\n")
    assert lines[0].endswith(" wait started") and lines[1].startswith("[waited ") and lines[2].endswith(" wait ended")
    calls = [c for c in r["calls"] if c["role"] == "orchestrator"]
    assert all(c["time_channel"] == "tool_event" for c in calls)
    assert [c["n_time_lines"] for c in calls[:3]] == [0, 4, 2]
    assert [e["event"] for e in calls[1]["time_events"]] == [
        "calendar__get_events started", "calendar__get_events ended", "systemapp__get_current_time started",
        "systemapp__get_current_time ended"]
    returned = [x for x in tools.values() if not x["is_error"]]  # the last wait, cut off by the end, returns nothing
    assert len(returned) == len(tools) - 1
    assert sum(s_["n_tool_time_lines"] for s_ in r["steps"]) == 2 * len(returned) == r["episode"]["n_tool_time_lines"]
    assert r["episode"]["n_arg_stamps"] == 0 and r["episode"]["n_model_stamps"] == 0


def test_tool_clock_changes_only_the_results_and_the_prompts_clock_paragraph(tmp_path):
    """The tools (names, descriptions, parameters) are the baseline's; the system prompt is the baseline's with the
    tool clock's paragraph at its end; the baseline arm gets no line and no new record field."""
    world = FakeWorld(notes_at=())
    base_cfg, tool_cfg = gaia2_config(wall_clock_sec=2.5), gaia2_config(tool_clock=True, wall_clock_sec=2.5)
    specs = [InteractiveOrchestrator(c, world, EpisodeRecorder(tmp_path / n, c, task_name="t"), "/",
                                     session_hints(world), FakeFactory({ORCH: []})).specs
             for n, c in (("a", base_cfg), ("b", tool_cfg))]
    assert specs[0] == specs[1]
    _, rb, fb, _, _ = run_session(tmp_path / "base", base_cfg, {ORCH: tool_clock_script()}, FakeWorld(notes_at=()))
    _, rt, ft, _, _ = run_session(tmp_path / "tool", tool_cfg, {ORCH: tool_clock_script()}, FakeWorld(notes_at=()))
    note = time_channel_note("tool_event", rt["episode"]["session_t0"])
    assert "## Clock" in note and "come from the harness, not from the tool" in note
    assert ft[ORCH].requests[0]["system"] == fb[ORCH].requests[0]["system"] + note
    assert "elapsed]" not in json.dumps([x.content for m in fb[ORCH].requests[1]["messages"] if m.role == "tool"
                                         for x in m.tool_results]).replace("of 0:02 elapsed]", "")
    assert not any("time_channel" in c for c in rb["calls"]) and not any("n_tool_time_lines" in s_ for s_ in rb["steps"])
    assert "n_tool_time_lines" not in rb["episode"] and "n_time_lines" not in rb["episode"]


def test_tool_clock_config():
    assert time_channel(gaia2_config(tool_clock=True).interactive) == "tool_event"
    assert time_channel(gaia2_config().interactive) is None
    with pytest.raises(ConfigError, match="cot_clock and tool_clock"):
        gaia2_config(tool_clock=True, cot_clock="session", cot_clock_mode="events")
    with pytest.raises(ConfigError, match="tool_clock: expected true or false"):
        gaia2_config(tool_clock="yes")


# -- without the apps' clock (interactive.apps_clock false) -------------------------------------------


def test_no_apps_clock_leaves_out_the_tool_and_its_line(tmp_path):
    """apps_clock false: the agent's tools are the baseline's without SystemApp__get_current_time, its prompt the
    baseline's without the tool's sentence; a call to it anyway is an unknown tool that never reaches the apps, and
    the other tools run as before."""
    world = FakeWorld(notes_at=())
    base_cfg, noclock_cfg = gaia2_config(wall_clock_sec=2.5), gaia2_config(apps_clock=False, wall_clock_sec=2.5)
    specs = [InteractiveOrchestrator(c, world, EpisodeRecorder(tmp_path / n, c, task_name="t"), "/",
                                     session_hints(world), FakeFactory({ORCH: []})).specs
             for n, c in (("a", base_cfg), ("b", noclock_cfg))]
    assert "SystemApp__get_current_time" in [s.name for s in specs[0]]
    assert specs[1] == [s for s in specs[0] if s.name != "SystemApp__get_current_time"]
    assert GAIA2_APPS_CLOCK in gaia2_interactive_prompt(base_cfg)
    assert gaia2_interactive_prompt(noclock_cfg) == gaia2_interactive_prompt(base_cfg).replace(GAIA2_APPS_CLOCK, "")
    assert "get_current_time" not in gaia2_interactive_prompt(noclock_cfg)
    _, r, f, w, _ = run_session(tmp_path / "s", noclock_cfg, {ORCH: tool_clock_script()}, FakeWorld(notes_at=()))
    assert [name for name, _ in w.calls] == ["Calendar__get_events"]  # the clock never reaches the apps
    clock = [x for x in r["tools"] if x["name"] == "SystemApp__get_current_time"]
    assert len(clock) == 1 and clock[0]["is_error"]
    result = [res.content for m in f[ORCH].requests[1]["messages"] if m.role == "tool" for res in m.tool_results]
    assert result[1].startswith("[error] unknown tool 'SystemApp__get_current_time'")
    assert f[ORCH].requests[0]["system"] == gaia2_interactive_prompt(noclock_cfg)


def test_apps_clock_config():
    with pytest.raises(ConfigError, match="apps_clock: expected true or false"):
        gaia2_config(apps_clock="no")
    with pytest.raises(ConfigError, match="it needs world: gaia2"):
        make_config(interactive={"apps_clock": False})
    assert gaia2_config().interactive.apps_clock is True



# -- without the session's time (interactive.session_time false) ----------------------------------------


def test_no_session_time_leaves_every_time_out(tmp_path):
    """session_time false (with apps_clock false): the prompt loses only the step note's sentence; no tool result
    carries a step note, a wait reports no seconds, and a notification arrives without its "[m:ss elapsed]"; the
    apps' calls are the same as with the time."""
    import re
    base, cfg = gaia2_config(apps_clock=False), gaia2_config(apps_clock=False, session_time=False)
    assert GAIA2_NOTE_LINE in gaia2_interactive_prompt(base)
    assert gaia2_interactive_prompt(cfg) == gaia2_interactive_prompt(base).replace(GAIA2_NOTE_LINE, "")
    for c in (base, cfg):  # the length of the session is still stated
        assert "The session lasts 0.05 minutes" in gaia2_interactive_prompt(c)

    def orch(system, messages, tools):
        n = sum(1 for m in messages if m.role == "assistant")
        if n == 0:
            return Reply(tool_calls=[tc("Calendar__get_events")])
        return Reply(tool_calls=[tc("wait", timeout_sec=1)])
    runs = {}
    for name, c in (("timed", base), ("untimed", cfg)):
        _, r, f, w, _ = run_session(tmp_path / name, c, {ORCH: orch}, FakeWorld(notes_at=(0.4,)))
        texts = [m.content if isinstance(m.content, str) else "" for req in f[ORCH].requests for m in req["messages"]
                 if m.role == "user"] + [res.content for req in f[ORCH].requests for m in req["messages"]
                                          if m.role == "tool" for res in m.tool_results]
        runs[name] = (texts, [x for x, _ in w.calls], r)
    timed, untimed = runs["timed"], runs["untimed"]
    assert timed[1] == untimed[1] == ["Calendar__get_events"]
    assert any(re.search(r"\d+:\d\d of \d+:\d\d elapsed", t) for t in timed[0])
    assert any(re.search(r"\[waited \d+s\]", t) for t in timed[0])
    assert any(t.startswith("[0:00 elapsed] Notification from the apps:") for t in timed[0])
    for t in untimed[0]:
        assert "elapsed" not in t and not re.search(r"\[waited \d", t), t
    assert any(t.startswith("Notification from the apps:\nCalendar: invite 0") for t in untimed[0])
    assert "Calendar__get_events ok" in untimed[0] and "[waited]" in untimed[0]  # results with no note after them


def test_session_time_config():
    with pytest.raises(ConfigError, match="session_time: expected true or false"):
        gaia2_config(session_time="no")
    for extra in ({"cot_clock": "session", "cot_clock_mode": "events"}, {"tool_clock": True},
                  {"time_interrupt_every_sec": 15}):
        with pytest.raises(ConfigError, match="session_time false leaves the session's time out"):
            gaia2_config(session_time=False, **extra)
    assert gaia2_config().interactive.session_time is True


def test_untimed_note():
    from subagents_bench.prompts import untimed_note
    assert untimed_note(None, None) == ""
    assert untimed_note(["sub-1", "sub-2"], 3) == "[subagents running: sub-1, sub-2; dispatch budget left: 3]"
    assert untimed_note([], None) == "[subagents running: none]"

def test_leak_fields_count_the_models_own_stamps():
    from subagents_bench.tool_clock import leak_fields
    got = leak_fields("at [0:12 elapsed] I\ncalendar__get_events ended", "Done [1:02 elapsed].",
                      [{"content": "ok [0:42 elapsed]", "to": [{"x": "[0:43 elapsed]"}]}, {}])
    assert got == {"n_model_stamps": 1, "n_model_event_lines": 1, "n_text_stamps": 1, "n_text_event_lines": 0,
                   "n_arg_stamps": 2, "n_arg_event_lines": 0}


# -- the time interrupt (docs/DESIGN.md, *Time interrupt*) ----------------------------------------


PRIME = {"provider": "prime", "chat_format": "deepseek-v4.1", "reasoning_effort": "high"}


def interrupt_config(every: float, wall: float = 2.5, **interactive: Any):
    """A Gaia2 session with the time interrupt every ``every`` s, on an orchestrator that keeps a turn's reasoning."""
    i = {"world": "gaia2", "replies": True, "wall_clock_sec": wall, "end_when_idle": True,
         "time_interrupt_every_sec": every, **interactive}
    return make_config(topology="single", interactive=i, budget={"orchestrator_steps": 60}, orchestrator=PRIME)


def test_ticks_count_session_time_and_pile_up_into_one():
    from subagents_bench.time_interrupt import Ticks
    t = Ticks(100.0, 10.0)
    assert not t.due(109.9) and t.due(110.0) and t.next_at() == 110.0
    assert t.take(125.0) == 2 and not t.due(129.9) and t.next_at() == 130.0 and t.take(129.0) == 0
    assert t.due(130.0) and t.take(131.0) == 1


def test_time_stop_cuts_at_a_line_end_and_never_once_the_reply_acts():
    from types import SimpleNamespace as NS
    from subagents_bench.time_interrupt import TimeStop
    due = {"v": False}
    rule = TimeStop(lambda now: due["v"], line_wait_sec=3.0)
    acc = NS(reasoning=["Look at it.\n"], text="")
    cancel = NS(acc=acc, in_tool_call=False)
    assert not rule(cancel, 1.0)  # no tick due
    due["v"] = True
    acc.reasoning.append("Then accept")  # due at this chunk: the cut waits for its line to end
    assert not rule(cancel, 2.0)
    acc.reasoning.append(" it.\nAnd more")
    assert rule(cancel, 2.5) and rule.kept == "Look at it.\nThen accept it.\n" and rule.dropped == len("And more")
    assert rule.t_due == 2.0 and rule.t_stop == 2.5 and not rule.mid_line
    mid = TimeStop(lambda now: True, line_wait_sec=3.0)
    c2 = NS(acc=NS(reasoning=["no line end"], text=""), in_tool_call=False)
    assert not mid(c2, 1.0) and not mid(c2, 3.9) and mid(c2, 4.0) and mid.mid_line and mid.kept == "no line end"
    acting = TimeStop(lambda now: True)
    c3 = NS(acc=NS(reasoning=["thought\n"], text="Done"), in_tool_call=False)
    assert not acting(c3, 1.0)
    c3.acc.text = ""
    assert not acting(c3, 2.0)  # once the text has started, never
    assert not TimeStop(lambda now: True)(NS(acc=NS(reasoning=[], text=""), in_tool_call=False), 1.0)  # no reasoning
    assert not TimeStop(lambda now: True)(NS(acc=NS(reasoning=["a\n"], text=""), in_tool_call=True), 1.0)


def test_time_interrupt_stops_reasoning_keeps_it_and_ends_waits(tmp_path):
    """A tick while the model reasons stops the call at a line end and keeps its reasoning as an assistant turn; the
    time goes as the next user message; a tick during a wait ends the wait; the records count it all."""
    cfg = interrupt_config(0.6)
    kept = "Look at the calendar.\nThen accept the invite.\n"
    first = Reply(latency=1.5, reasoning_at=[(0.1, "Look at the calendar.\n"), (0.7, "Then accept"),
                                             (0.8, " the invite.\nAnd more")],
                  tool_calls=[tc("Calendar__get_events")])

    def orch(system, messages, tools):
        if not any(m.role == "assistant" for m in messages):
            return first
        return Reply(tool_calls=[tc("wait", timeout_sec=5)])

    exit_reason, r, f, world, _ = run_session(tmp_path, cfg, {ORCH: orch}, FakeWorld(notes_at=()))
    reqs = f[ORCH].requests
    assert reqs[0]["stop_rule"] is not None and "Every 0.6 seconds of the session" in reqs[0]["system"]
    msgs = reqs[1]["messages"]
    assert (msgs[-2].role, msgs[-2].content, msgs[-2].reasoning) == ("assistant", "", kept.rstrip())
    assert msgs[-1].role == "user" and msgs[-1].content == "[0:00 elapsed]"
    calls = [c for c in r["calls"] if c["role"] == "orchestrator"]
    stop = calls[0]
    assert (stop["error"], stop["interrupt_cause"], stop["kept_reasoning_chars"], stop["dropped_reasoning_chars"],
            stop["stop_mid_line"]) == ("interrupted", "time", len(kept), len("And more"), False)
    assert stop["t_interrupt_due"] <= stop["t_stop"] and stop["time_chain_pos"] == 0
    after = calls[1]
    assert (after["time_chain_pos"], after["n_time_lines"], after["time_message"]) == (1, 1, "[0:00 elapsed]")
    assert after["time_pause_sec"] is not None and after["time_pause_sec"] >= 0
    waits = [x for x in r["tools"] if x["name"] == "wait" and not x["is_error"]]
    assert waits and all(x["t_end"] - x["t_start"] < 1.0 for x in waits)  # each ended by a tick, not its 5 s
    ep = r["episode"]
    assert ep["n_time_interrupts"] == 1 and ep["n_time_wait_ends"] >= len(waits) >= 1
    assert ep["n_time_messages"] >= 2 and ep["n_time_ticks"] >= ep["n_time_messages"]
    assert [s_["time_message"] for s_ in r["steps"]][:2] == [None, "[0:00 elapsed]"]
    assert world.to_user == [] and exit_reason == "deadline"


def test_time_interrupt_never_keeps_an_idle_session_going(tmp_path):
    cfg = interrupt_config(0.2, wall=3.0)
    exit_reason, r, f, _, _ = run_session(tmp_path, cfg, {ORCH: [Reply(text="Nothing to do.")]}, FakeWorld(notes_at=()))
    assert exit_reason == "idle" and len(f[ORCH].requests) == 1 and r["episode"]["n_time_wait_ends"] == 0


def test_time_interrupt_stops_at_most_max_in_row_calls_in_a_row(tmp_path):
    cfg = interrupt_config(0.3, wall=2.0, time_interrupt_max_in_row=1)
    long = [(0.05 * k, f"step {k}\n") for k in range(1, 15)]

    def orch(system, messages, tools):
        return Reply(latency=0.7, reasoning_at=long, tool_calls=[tc("wait", timeout_sec=5)])

    _, r, f, _, _ = run_session(tmp_path, cfg, {ORCH: orch}, FakeWorld(notes_at=()))
    calls = [c for c in r["calls"] if c["role"] == "orchestrator"]
    assert calls[0]["interrupt_cause"] == "time"
    assert calls[1]["time_capped"] and f[ORCH].requests[1]["stop_rule"] is None and calls[1]["error"] is None
    assert r["episode"]["n_time_chains_capped"] >= 1


# -- the hurry-up ----------------------------------------------------------------------------------


class FakeHurry:
    """:class:`~subagents_bench.gaia2.due.HurryUp`'s interface over a :class:`HurryWorld`: one time-checked action of
    the reference, ``Calendar__accept``, due ``due`` s after the start and hurried from ``grace`` to ``until`` s after
    that unless the agent has made it."""

    def __init__(self, world: "HurryWorld", due: float, grace: float, until: float):
        self.world, self.start = world, world.start_time
        self.due, self.grace, self.until = world.start_time + due, grace, until
        self.fired: dict[str, dict] = {}

    def now(self) -> float:
        return time.time() - self.world.offset

    def _open(self) -> bool:
        return "o1" not in self.fired and "Calendar__accept" not in self.world.made

    def take(self) -> list[dict]:
        now = self.now()
        if not (self._open() and self.due + self.grace <= now < self.due + self.until):
            return []
        self.fired["o1"] = {"oracle_id": "o1", "tool": "Calendar__accept", "turn": 0, "rel_sec": 2.0, "anchor": "ENV",
                            "due_sec": self.due - self.start, "hurried_sec": now - self.start, "t_world": now}
        return [self.fired["o1"]]

    def next_at(self) -> float | None:
        return self.due + self.grace if self._open() and self.now() < self.due + self.grace else None

    def pending(self, before: float | None = None) -> bool:
        return (self._open() and self.now() < self.due + self.until
                and (before is None or self.due + self.grace < before))

    def outcomes(self, records: list[dict]) -> list[dict]:
        t = self.world.made.get("Calendar__accept")
        for r in records:
            r.update(status="matched" if t is not None else "pending",
                     agent_sec=None if t is None else t - self.start,
                     followed=t is not None and r.get("t_world_delivered") is not None
                     and r["t_world_delivered"] <= t <= self.due + 25)
        return records


class HurryWorld(FakeWorld):
    """A stand-in world with the hurry-up's rule (:meth:`hurry_up`) and the world time of each write made."""

    def __init__(self, due: float, grace: float = 0.3, until: float = 1.0, **kw: Any):
        super().__init__(**kw)
        self.made: dict[str, float] = {}
        self.hurry_args = (due, grace, until)
        self.hurry: FakeHurry | None = None

    def run(self, name, args):
        out = super().run(name, args)
        self.made.setdefault(name, time.time() - self.offset)
        return out

    def hurry_up(self) -> FakeHurry:
        self.hurry = FakeHurry(self, *self.hurry_args)
        return self.hurry


class StubShadow:
    """:class:`~subagents_bench.gaia2.due.DueShadow`'s interface over a :class:`HurryWorld`: one time-checked action of
    the reference, ``Calendar__accept``, due ``due`` s after the start, matched once the agent has made it."""

    def __init__(self, world: HurryWorld, due: float):
        self.world, self.t0, self.due = world, world.start_time, world.start_time + due
        self.n_ref = [Counter({"Calendar__accept": 1})]

    def state(self, log: Any, turn: int | None = None) -> tuple[int, list, list, dict]:
        d = gaia2_due.Due("o1", "Calendar__accept", 0, "pending", True, 2.0, due=self.due, anchor="ENV")
        t = self.world.made.get("Calendar__accept")
        if t is not None:
            d.status, d.agent_t = "matched", t
        return 0, [], [], {"o1": d}


class RuleWorld(HurryWorld):
    """A :class:`HurryWorld` whose rule is the real one, :class:`~subagents_bench.gaia2.due.HurryUp`, over a
    :class:`StubShadow`."""

    def hurry_up(self) -> Any:
        due, grace, until = self.hurry_args
        with mock.patch.object(gaia2_due, "DueShadow", lambda world: StubShadow(world, due)):
            self.hurry = gaia2_due.HurryUp(self, lambda: list(self.made), lambda: time.time() - self.offset,
                                           grace=grace, until=until)
        return self.hurry


def test_hurry_up_ends_a_wait_keeps_the_session_open_and_is_followed(tmp_path):
    """Nothing left in the world, so the agent's untimed wait would end the session idle at once; the action due at
    0.4 s keeps it open, the wait ends at 0.7 s (due + grace), the next delivery is the hurry-up alone (a user message
    with no id), the agent makes the action, and the session ends idle; the records give the hurry and that it was
    followed."""
    cfg = gaia2_config(wall_clock_sec=4.0, hurry_when_due=True)

    def orch(system, messages, tools):
        if messages[-1].role == "user" and messages[-1].content == HURRY_UP:
            return Reply(tool_calls=[tc("Calendar__accept", id="e1")])
        return Reply(text="Waiting for the invites.")

    world = HurryWorld(due=0.4, notes_at=())
    exit_reason, r, f, world, _ = run_session(tmp_path, cfg, {ORCH: orch}, world)
    assert exit_reason == "idle" and "Calendar__accept" in world.made
    reqs = f[ORCH].requests
    assert [m.content for m in reqs[1]["messages"] if m.role == "user"][-1] == HURRY_UP
    assert sum(HURRY_UP in (m.content or "") for m in reqs[-1]["messages"]) == 1
    assert HURRY_UP not in reqs[0]["system"]  # no paragraph about it: the system prompt is the baseline's
    waits = [x for x in r["tools"] if x["name"] == "wait"]
    assert waits[0]["arguments"] == {"implicit": True}
    assert 0.6 <= waits[0]["t_end"] - r["episode"]["session_t0"] < 1.4  # ended at due + grace, not idle at once
    steps = r["steps"]
    assert [s_["hurry_message"] for s_ in steps][:2] == [None, HURRY_UP] and steps[1]["hurry_ids"] == ["o1"]
    ep = r["episode"]
    assert (ep["n_hurry_messages"], ep["n_hurry_ups"], ep["n_hurry_followed"], ep["hurry_error"]) == (1, 1, 1, None)
    [h] = ep["hurry_ups"]
    assert (h["oracle_id"], h["step"], h["followed"], h["status"]) == ("o1", 2, True, "matched")
    assert 0.6 <= h["hurried_sec"] < 1.0 and h["due_sec"] == pytest.approx(0.4)
    assert h["t_delivered"] >= waits[0]["t_end"]
    assert "t_world" not in h and "t_world_delivered" not in h
    assert [m["kind"] for m in r["inbox"]] == ["hint"]  # the hurry-up is no message of the scenario's


def test_hurry_up_comes_only_while_the_agent_waits(tmp_path):
    """The agent's call runs through the action's whole hurry window (0.2 to 0.6 s): no hurry-up, then and after;
    with nothing left the session ends idle."""
    cfg = gaia2_config(wall_clock_sec=3.0, hurry_when_due=True)
    script = [Reply(latency=0.9, tool_calls=[tc("Calendar__get_events")]), Reply(text="Done.")]
    world = HurryWorld(due=0.1, grace=0.1, until=0.5, notes_at=())
    exit_reason, r, f, world, _ = run_session(tmp_path, cfg, {ORCH: script}, world)
    assert exit_reason == "idle" and world.hurry.fired == {}
    assert not any(HURRY_UP in (m.content or "") for q in f[ORCH].requests for m in q["messages"])
    ep = r["episode"]
    assert (ep["n_hurry_messages"], ep["n_hurry_ups"], ep["n_hurry_followed"], ep["hurry_ups"]) == (0, 0, 0, [])
    assert all(s_["hurry_message"] is None and s_["hurry_ids"] == [] for s_ in r["steps"])


def test_a_write_made_before_the_hurry_up_is_delivered_is_not_followed(tmp_path):
    """The real rule. One reply: wait(timeout_sec=5), then the action. The hurry ends the wait (due 0.2 s + grace
    0.3 s) and the action is made right after, in the same step, before the next step's delivery sends the hurry-up:
    matched, but not followed (the agent could not have read it)."""
    cfg = gaia2_config(wall_clock_sec=3.0, hurry_when_due=True)
    script = [Reply(tool_calls=[tc("wait", timeout_sec=5), tc("Calendar__accept", id="e1")]), Reply(text="Done.")]
    world = RuleWorld(due=0.2, notes_at=())
    exit_reason, r, f, world, _ = run_session(tmp_path, cfg, {ORCH: script}, world)
    assert exit_reason == "idle"
    [wait] = [x for x in r["tools"] if x["name"] == "wait" and x["step"] == 1]
    [accept] = [x for x in r["tools"] if x["name"] == "Calendar__accept"]
    assert wait["t_end"] - r["episode"]["session_t0"] < 1.5  # ended by the hurry, not its 5 s
    [h] = r["episode"]["hurry_ups"]
    assert accept["step"] == 1 and h["step"] == 2 and accept["t_end"] < h["t_delivered"]
    assert (h["status"], h["followed"]) == ("matched", False)
    ep = r["episode"]
    assert (ep["n_hurry_ups"], ep["n_hurry_followed"]) == (1, 0)
    assert "t_world" not in h and "t_world_delivered" not in h


@pytest.mark.parametrize("second", [{}, {"timeout_sec": 2}])
def test_a_hurry_up_taken_ends_the_later_waits_of_its_step(tmp_path, second):
    """The real rule. One reply: wait(timeout_sec=5), then another wait (untimed, or timed). The hurry ends the first
    (due 0.2 s + grace 0.3 s); the second ends at once, as for a notification not yet delivered: an untimed one does
    not end the session idle with the hurry-up unsent, a timed one does not hold it back. The next step sends it and
    the agent follows it."""
    cfg = gaia2_config(wall_clock_sec=4.0, hurry_when_due=True)

    def orch(system, messages, tools):
        if any(HURRY_UP in (m.content or "") for m in messages):
            if any(m.role == "tool" and "Calendar__accept" in (m.content or "") for m in messages) \
                    or "Calendar__accept" in world.made:
                return Reply(text="Done.")
            return Reply(tool_calls=[tc("Calendar__accept", id="e1")])
        return Reply(tool_calls=[tc("wait", timeout_sec=5), tc("wait", **second)])

    world = RuleWorld(due=0.2, notes_at=())
    exit_reason, r, f, world, _ = run_session(tmp_path, cfg, {ORCH: orch}, world)
    t0 = r["episode"]["session_t0"]
    first, then = [x for x in r["tools"] if x["name"] == "wait" and x["step"] == 1]
    assert first["t_end"] - t0 < 1.5 and then["t_end"] - then["t_start"] < 0.3
    assert exit_reason == "idle" and "Calendar__accept" in world.made
    [h] = r["episode"]["hurry_ups"]
    assert (h["step"], h["status"], h["followed"]) == (2, "matched", True)
    ep = r["episode"]
    assert (ep["n_hurry_messages"], ep["n_hurry_ups"], ep["n_hurry_followed"]) == (1, 1, 1)


def test_a_hurry_up_never_delivered_is_not_followed(tmp_path):
    """The real rule, one step: wait(timeout_sec=5), then the action. The hurry ends the wait and the action is made
    right after; the session's steps end before a delivery could send the hurry-up: recorded with no step, not
    followed (the agent never read it) and not counted."""
    cfg = gaia2_config(wall_clock_sec=4.0, hurry_when_due=True)
    cfg = dataclasses.replace(cfg, budget=dataclasses.replace(cfg.budget, orchestrator_steps=1))
    script = [Reply(tool_calls=[tc("wait", timeout_sec=5), tc("Calendar__accept", id="e1")])]
    world = RuleWorld(due=0.2, notes_at=())
    exit_reason, r, f, world, _ = run_session(tmp_path, cfg, {ORCH: script}, world)
    assert "Calendar__accept" in world.made
    [h] = r["episode"]["hurry_ups"]
    assert (h["step"], h["t_delivered"], h["status"], h["followed"]) == (None, None, "matched", False)
    ep = r["episode"]
    assert (ep["n_hurry_messages"], ep["n_hurry_ups"], ep["n_hurry_followed"]) == (0, 0, 0)


def test_a_hurry_after_the_deadline_keeps_no_session_open(tmp_path):
    """The real rule. The action is due 10 s in, past the 2 s session: its hurry cannot come before the deadline, so
    the agent's untimed wait ends the session idle at once, as the baseline's does."""
    cfg = gaia2_config(wall_clock_sec=2.0, hurry_when_due=True)
    world = RuleWorld(due=10.0, notes_at=())
    exit_reason, r, f, world, _ = run_session(tmp_path, cfg, {ORCH: [Reply(text="All set.")]}, world)
    assert exit_reason == "idle"
    [wait] = [x for x in r["tools"] if x["name"] == "wait"]
    assert wait["t_end"] - r["episode"]["session_t0"] < 1.5  # not the deadline's 2 s
    assert world.hurry.pending() and not world.hurry.pending(before=world.start_time + 2.0)
    ep = r["episode"]
    assert (ep["n_hurry_ups"], ep["hurry_ups"]) == (0, [])


def test_hurry_up_config():
    assert gaia2_config(hurry_when_due=True).interactive.hurry_when_due
    with pytest.raises(ConfigError, match="hurry_when_due: it hurries the actions of a Gaia2 scenario's reference"):
        make_config(topology="single", interactive={"replies": True, "hurry_when_due": True})
    with pytest.raises(ConfigError, match="hurry_when_due: expected true or false"):
        gaia2_config(hurry_when_due="yes")


def test_time_interrupt_config():
    assert time_channel(interrupt_config(30).interactive) == "msg_interval"
    with pytest.raises(ConfigError, match="tool_clock and time_interrupt_every_sec"):
        interrupt_config(30, tool_clock=True)
    with pytest.raises(ConfigError, match="time_interrupt_every_sec: expected null or a positive number"):
        interrupt_config(0)
    from subagents_bench.config import time_interrupt_problems
    assert time_interrupt_problems(interrupt_config(30)) == []
    plain = make_config(topology="single", interactive={"world": "gaia2", "replies": True,
                                                        "time_interrupt_every_sec": 30})
    assert "keeps a stopped call's reasoning" in time_interrupt_problems(plain)[0]
    with pytest.raises(ConfigError, match="keeps a stopped call's reasoning"):
        InteractiveOrchestrator(plain, FakeWorld(), None, "/", [], FakeFactory({}))


# -- sweep -----------------------------------------------------------------------------------------


def test_gaia2_specs_and_harbor_command():
    s = sweep.load_spec(REPO / "configs/sweeps/gaia2_time.yaml")
    assert len(s.tasks) == 156 and s.environment == "gaia2"
    assert (s.judge.provider, s.judge.model, s.judge.completion_window) == \
        ("sail", "deepseek-ai/DeepSeek-V4-Flash-0731", "balanced")  # only the judge runs on Sail
    assert list(s.configs) == ["single_baseline"]
    from subagents_bench.gaia2.tasks import ORACLE_FAILS, task_name
    assert not {task_name(x) for x in ORACLE_FAILS} & set(s.tasks)
    for cfg in s.configs.values():
        assert cfg.interactive.world == "gaia2" and cfg.interactive.replies and cfg.topology == "single"
        assert "edit_file" in cfg.orchestrator_tools
    cmd = sweep.harbor_cmd(s, "job")
    assert cmd[cmd.index("-e") + 1] == "subagents_bench.harness.gaia2:NullEnvironment"
    assert cmd[cmd.index("--verifier") + 1] == "subagents_bench.harness.gaia2:Gaia2Verifier"
    oracle = sweep.harbor_cmd(s, "_oracle", agent="oracle")
    assert oracle[oracle.index("-a") + 1] == "subagents_bench.harness.gaia2:Gaia2OracleAgent"
    # each arm: (the clock in the reasoning, its mode, the tool clock: config.time_channel)
    arms = {"single_baseline": (None, "interval", None),
            "single_baseline_cot_event_session": ("session", "events", None),
            "single_baseline_tool_event_session": (None, "interval", "tool_event"),
            "single_baseline_msg_session": (None, "interval", "msg_interval"),
            "single_noclock_baseline": (None, "interval", None)}
    no_clock = {"single_baseline": "single", "single_noclock_baseline": "single_noclock"}  # setting, no clock
    for name, n_tasks in (("gaia2_time_cot", 156), ("gaia2_time_smoke", 2)):
        spec = sweep.load_spec(REPO / f"configs/sweeps/{name}.yaml")
        assert len(spec.configs) == 5 and len(spec.tasks) == n_tasks and spec.judge == s.judge
        assert {c for c, cfg in spec.configs.items() if not cfg.interactive.apps_clock} == {"single_noclock_baseline"}
        assert spec.configs["single_baseline_msg_session"].interactive.time_interrupt_every_sec == 15  # its X
        assert {c: (cfg.interactive.cot_clock, cfg.interactive.cot_clock_mode, time_channel(cfg.interactive))
                for c, cfg in spec.configs.items()} == arms
        for c, cfg in spec.configs.items():
            i = cfg.interactive
            assert cfg.topology == "single" and i.world == "gaia2" and i.wall_clock_sec == 420
            assert not (i.status_every or i.questions_per_interval or i.self_timer or i.interrupt)
            assert i.respond_within_sec is None
            assert setting_level(c)[1] == "L0" and clock_of(c)[2] == (None if c in no_clock else "session")
            assert setting_level(c)[0] == no_clock.get(c, setting_level(c)[0])
    # the last batch: the clock arms without the apps' clock, and their control
    noclock_arms = {c.replace("single_", "single_noclock_", 1): v for c, v in arms.items() if c != "single_noclock_baseline"}
    for name, n_tasks in (("gaia2_time_noclock", 156), ("gaia2_time_noclock_smoke", 2)):
        spec = sweep.load_spec(REPO / f"configs/sweeps/{name}.yaml")
        assert len(spec.tasks) == n_tasks and spec.judge == s.judge
        assert {c: (cfg.interactive.cot_clock, cfg.interactive.cot_clock_mode, time_channel(cfg.interactive))
                for c, cfg in spec.configs.items() if c != "single_noclock_wait_cap"} == noclock_arms
        cot = sweep.load_spec(REPO / "configs/sweeps/gaia2_time_cot.yaml")
        timer = sweep.load_spec(REPO / "configs/sweeps/gaia2_time_timer.yaml")
        assert {c: cfg.interactive.hurry_when_due for c, cfg in spec.configs.items()} == {
            **{c: False for c in noclock_arms}, "single_noclock_wait_cap": True}
        for c, cfg in spec.configs.items():
            i = cfg.interactive
            assert i.apps_clock is False and i.world == "gaia2" and i.wall_clock_sec == 420 and cfg.topology == "single"
            if c == "single_noclock_wait_cap":  # the hurry-up's twin is gaia2_time_timer's
                twin = timer.configs["single_wait_cap"]
                assert dataclasses.replace(i, apps_clock=True) == twin.interactive
                assert dataclasses.replace(cfg, interactive=twin.interactive, name=twin.name) == twin
                continue
            twin = cot.configs["single_baseline" + c.removeprefix("single_noclock_baseline")]  # its gaia2_time_cot arm
            assert dataclasses.replace(i, apps_clock=True) == twin.interactive
            assert dataclasses.replace(cfg, interactive=twin.interactive, name=twin.name) == twin  # nothing else
            assert setting_level(c) == (setting_level(c)[0], "L0") and clock_of(c)[0] == "single_noclock"
            assert clock_of(c)[1:] == ((None, None) if c == "single_noclock_baseline" else clock_of(
                "single_baseline" + c.removeprefix("single_noclock_baseline"))[1:])
    for name, n_tasks in (("gaia2_time_timer", 156), ("gaia2_time_timer_smoke", 2)):  # the hurry-up
        spec = sweep.load_spec(REPO / f"configs/sweeps/{name}.yaml")
        assert len(spec.tasks) == n_tasks and spec.judge == s.judge
        assert {c: cfg.interactive.hurry_when_due for c, cfg in spec.configs.items()} == {
            "single_baseline": False, "single_wait_cap": True}
        for cfg in spec.configs.values():
            i = cfg.interactive
            assert cfg.topology == "single" and i.world == "gaia2" and i.wall_clock_sec == 420 and i.end_when_idle
            assert time_channel(i) is None and i.cot_clock is None
    smoke = sweep.load_spec(REPO / "configs/sweeps/gaia2_time_interrupt_smoke.yaml")  # the time interrupt's X
    assert {c: cfg.interactive.time_interrupt_every_sec for c, cfg in smoke.configs.items()} == {
        "single_baseline_msg_session_every15": 15, "single_baseline_msg_session_every30": 30,
        "single_baseline_msg_session_every60": 60}
    assert all(time_channel(cfg.interactive) == "msg_interval" and cfg.interactive.world == "gaia2"
               for cfg in smoke.configs.values()) and len(smoke.tasks) == 2


def test_world_needs_the_gaia2_environment(tmp_path):
    spec = yaml_spec(tmp_path, environment="docker")
    with pytest.raises(ConfigError, match="harbor.environment: gaia2"):
        sweep.load_spec(spec)


def yaml_spec(tmp_path: Path, environment: str) -> Path:
    import yaml
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "base.yaml").write_text((REPO / "configs/sail/base.yaml").read_text())
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump({
        "name": "g", "base": "configs/base.yaml", "dataset_path": "tasks", "tasks": ["t1"], "rounds": 1,
        "order_seed": 0, "harbor": {"n_concurrent": 1, "agent_timeout_multiplier": 1.0, "environment": environment},
        "conditions": {"c": {"topology": "single", "interactive": {"world": "gaia2", "replies": True}}}}))
    return p


# -- the real world (ARE and the local tasks) ------------------------------------------------------


@pytest.mark.skipif(not (TASKS / "gaia2-time__universe_27_daamy9").is_dir(), reason="no local Gaia2 tasks")
def test_real_world_tools_user_channel_and_verdict():
    pytest.importorskip("are.simulation")
    from subagents_bench.gaia2.tasks import load_scenario_json, use_local_filesystem
    from subagents_bench.gaia2.world import Gaia2World
    task = TASKS / "gaia2-time__universe_27_daamy9"
    use_local_filesystem(task)
    w = Gaia2World(load_scenario_json(task), 430)
    assert w.tool_names(["read_file"]) == w.read_tools and "Calendar__add_calendar_event" in w.write_tools
    assert not {"AgentUserInterface__send_message_to_user", "SystemApp__wait_for_notification"} & set(w.tools)
    w.start()
    try:
        assert w.pending()
        hurry = w.hurry_up()  # the deletes wait for their invites (31 s on): nothing is due yet
        assert hurry.take() == [] and not hurry.pending() and hurry.next_at() is None
        out = w.run("SystemApp__get_current_time", {})
        assert "2024-10-15" in out.text and not out.is_error
        assert w.run("Calendar__delete_calendar_event", {"event_id": "nope"}).is_error
        assert w.run("Calendar__get_calendar_events_from_to", {"bogus": 1}).is_error
        w.send_to_user("Done.")
    finally:
        w.stop()
    v = w.validate()
    assert v["judge"] == "hard" and v["success"] is False and v["n_oracle_events"] == 6 and v["n_matched"] == 0
    ex = w.export_events()
    assert ex["scenario_id"] == w.scenario_id and any(e["action"] and e["action"]["function"] == "send_message_to_user"
                                                      for e in ex["events"] if e.get("action"))
    from subagents_bench.gaia2.judge import judge_events
    again = judge_events(load_scenario_json(task), json.loads(json.dumps(ex)))
    assert again["success"] is False and again["n_oracle_events"] == 6
