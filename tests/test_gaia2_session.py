"""Gaia2 sessions (docs/DESIGN.md, *Gaia2*): the prompts and tools (the scenario's own messages only: no questions,
status checks or timers), the schedule (#1 alone), the config and sweep rules, the verifier's rewards, and a whole
interactive session against a stand-in world with fake models (no ARE needed); then, when ARE and a local copy of the
tasks are there, the real world and judge on one scenario."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from fakes import ORCH, FakeFactory, Reply, assert_consistent, make_config, tc
from subagents_bench import sweep
from subagents_bench.analysis.levels import clock_of, setting_level
from subagents_bench.config import ConfigError, time_channel
from subagents_bench.environment import AgentStopped
from subagents_bench.gaia2 import schedule as gaia2_schedule
from subagents_bench.gaia2.judge import eval_json, rewards
from subagents_bench.gaia2.world import Note
from subagents_bench.harness.gaia2 import session_hints
from subagents_bench.interactive import GAIA2_REPLY_SPEC, GAIA2_WAIT_SPEC, InteractiveOrchestrator
from subagents_bench.llm import ToolSpec
from subagents_bench.prompts import (cot_events_note, cot_stamp, gaia2_interactive_prompt, gaia2_request_text,
                                     time_channel_note)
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


def test_leak_fields_count_the_models_own_stamps():
    from subagents_bench.tool_clock import leak_fields
    got = leak_fields("at [0:12 elapsed] I\ncalendar__get_events ended", "Done [1:02 elapsed].",
                      [{"content": "ok [0:42 elapsed]", "to": [{"x": "[0:43 elapsed]"}]}, {}])
    assert got == {"n_model_stamps": 1, "n_model_event_lines": 1, "n_text_stamps": 1, "n_text_event_lines": 0,
                   "n_arg_stamps": 2, "n_arg_event_lines": 0}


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
            "single_baseline_tool_event_session": (None, "interval", "tool_event")}
    for name, n_tasks in (("gaia2_time_cot", 156), ("gaia2_time_smoke", 2)):
        spec = sweep.load_spec(REPO / f"configs/sweeps/{name}.yaml")
        assert len(spec.configs) == 3 and len(spec.tasks) == n_tasks and spec.judge == s.judge
        assert {c: (cfg.interactive.cot_clock, cfg.interactive.cot_clock_mode, time_channel(cfg.interactive))
                for c, cfg in spec.configs.items()} == arms
        for c, cfg in spec.configs.items():
            i = cfg.interactive
            assert cfg.topology == "single" and i.world == "gaia2" and i.wall_clock_sec == 420
            assert not (i.status_every or i.questions_per_interval or i.self_timer or i.interrupt)
            assert i.respond_within_sec is None
            assert setting_level(c)[1] == "L0" and clock_of(c)[2] == (None if c == "single_baseline" else "session")
    assert not (REPO / "configs/sweeps/gaia2_time_timer.yaml").exists()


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
