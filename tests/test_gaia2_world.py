"""The Gaia2 world (``gaia2/world.py``) and its judging, on real scenarios when ARE and a local copy of the tasks are
there: a judge's error (its LLM engine's included) is no verdict, not a failure, and a billing error stops
``gaia2-judge``, which finds a trial's task from the spec's root; a turn starts even when the agent sends two
messages to the user within one tick (and an extra message then splits Gaia2's turns); a turn trigger's error is
recorded and the world goes on; a notification on its way never leaves the session idle; and ``stop()`` keeps the
notifications that came after the router's last pass."""

from __future__ import annotations

import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from subagents_bench import sweep
from subagents_bench.config import ModelConfig
from subagents_bench.harness.harbor_agent import task_path
from subagents_bench.llm import BillingError, ProviderError

REPO = Path(__file__).resolve().parents[1]
TASKS = REPO.parent / "gaia2-time" / "tasks"  # scripts/get_gaia2.sh's default
EMAIL = "universe_25_q6bpi4"  # one turn; the agent sends an email at +1 s; one new email at +30 s
TWO_TURNS = "universe_27_mhdfv6"  # turn 0 is one message to the user; turn 1's first email at +45 s after it
THREE_TURNS = "universe_26_6ko4br"


def real_task(name: str) -> Path:
    """The local task dir of scenario ``name``, its Files app on the local copy; skips without ARE or the task."""
    task = TASKS / f"gaia2-time__{name}"
    if not task.is_dir():
        pytest.skip("no local Gaia2 tasks")
    pytest.importorskip("are.simulation")
    from subagents_bench.gaia2.tasks import use_local_filesystem
    use_local_filesystem(task)
    return task


def oracle_export(scenario_json: str) -> dict:
    """``gaia2_events.json`` of a session that did exactly what the oracle did, when it did."""
    from are.simulation.data_handler.exporter import JsonScenarioExporter
    from are.simulation.types import EventType
    from subagents_bench.gaia2.world import MAX_DURATION_SEC, hard_judge_config, load_scenario, prepare
    s = load_scenario(scenario_json)
    prepare(s, hard_judge_config(), MAX_DURATION_SEC)
    return {"version": 1, "scenario_id": s.scenario_id, "offset": 0.0, "duration": MAX_DURATION_SEC,
            "events": [JsonScenarioExporter.convert_completed_event(e).model_dump(mode="json")
                       for e in s.oracle_run_event_log if e.event_type != EventType.VALIDATION]}


def calls(exported: dict, function: str) -> list[dict]:
    return [e for e in exported["events"] if (e.get("action") or {}).get("function") == function]


def reworded(exported: dict) -> dict:
    """The oracle's events with the email's text reworded: the official judge's LLM check reads it."""
    out = copy.deepcopy(exported)
    (email,) = calls(out, "send_email")
    for a in email["action"]["args"]:
        if a["name"] == "content":
            a["value"] = "Reworded. " + a["value"]
    return out


class Engine:
    """A judge model (a ChatClient's ``complete``): raises ``error``, else answers that the texts match."""

    def __init__(self, error: Exception | None = None):
        self.error, self.n_calls = error, 0

    def complete(self, system, messages, tools):
        self.n_calls += 1
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text="[[Success]] [[True]]")

    def close(self):
        pass


@pytest.fixture(scope="module")
def email_scenario():
    """(scenario JSON, the oracle's events with the email reworded) of EMAIL."""
    from subagents_bench.gaia2.tasks import load_scenario_json
    sj = load_scenario_json(real_task(EMAIL))
    return sj, reworded(oracle_export(sj))


def started(name: str):
    """A world of scenario ``name``, started."""
    from subagents_bench.gaia2.tasks import load_scenario_json
    from subagents_bench.gaia2.world import Gaia2World
    w = Gaia2World(load_scenario_json(real_task(name)), 430)
    w.start()
    return w


def wait_until(cond, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return cond()


def notification(w, text: str):
    """A notification as ARE queues one, now in the world's time."""
    from are.simulation.notification_system import Message, MessageType
    return Message(MessageType.ENVIRONMENT_NOTIFICATION, text,
                   datetime.fromtimestamp(w.env.time_manager.time(), tz=timezone.utc))


# -- where a trial's task is ----------------------------------------------------------------------


def test_task_path_relative_to_a_base(tmp_path, monkeypatch):
    trial = tmp_path / "jobs" / "j" / "t"
    trial.mkdir(parents=True)
    assert task_path(trial) is None and task_path(trial, tmp_path) is None
    (trial / "config.json").write_text(json.dumps({"task": {"path": "tasks/gaia2-time__x"}}))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert task_path(trial) == elsewhere / "tasks/gaia2-time__x"  # harbor's own use: its cwd
    assert task_path(trial, tmp_path) == tmp_path / "tasks/gaia2-time__x"
    (trial / "config.json").write_text(json.dumps({"task": {"path": "/abs/gaia2-time__x"}}))
    assert task_path(trial, tmp_path) == Path("/abs/gaia2-time__x")


# -- judge errors ---------------------------------------------------------------------------------


def test_llm_engine_errors_are_no_verdict(email_scenario):
    from subagents_bench.gaia2.judge import judge_events, llm_judge_config, rewards
    sj, exported = email_scenario
    engine = Engine(BillingError("402 insufficient balance", status=402))
    with pytest.raises(BillingError):
        judge_events(sj, exported, llm_judge_config(engine), "llm", "m", raise_errors=(BillingError,))
    assert engine.n_calls == 1  # the reworded email reached the LLM check
    engine = Engine(ProviderError("503 retries exhausted", status=503))
    v = judge_events(sj, exported, llm_judge_config(engine), "llm", "m", raise_errors=(BillingError,))
    assert engine.n_calls == 1
    assert v["success"] is None and v["error"] == "ProviderError: 503 retries exhausted" and v["rationale"] is None
    assert rewards(v) == {"reward": 0.0, "n_resolved": 0.0, "visible_ok": 1.0, "grader_failed": 1.0, "judge_llm": 0.0}
    engine = Engine()
    v = judge_events(sj, exported, llm_judge_config(engine), "llm", "m")
    assert engine.n_calls > 0 and v["success"] is True and v["error"] is None and v["n_matched"] == v["n_oracle_events"]


def test_a_hard_judge_error_is_a_grader_failure(email_scenario, tmp_path):
    """In the session: an error inside ARE's judge (which it catches) gives no verdict, and the trial is a grader
    failure (``write_results``, the verifier's rewards), never a silent 0."""
    pytest.importorskip("harbor")
    from are.simulation.environment import Environment
    from are.simulation.types import EventLog
    from subagents_bench.gaia2.judge import completed_events, rewards
    from subagents_bench.gaia2.world import MAX_DURATION_SEC, hard_judge_config, load_scenario, prepare, verdict
    from subagents_bench.harness.gaia2 import write_results
    sj, exported = email_scenario
    s = load_scenario(sj)
    judge, _ = prepare(s, hard_judge_config(), MAX_DURATION_SEC)

    def broken(env):
        raise KeyError("no such event")

    judge.update_state = broken  # called inside ARE's validate_current_turn, which catches what it raises
    env = Environment()
    env.event_log = EventLog.from_list_view(completed_events(sj, exported))
    world = SimpleNamespace(scenario_id=s.scenario_id, stop=lambda: None, export_events=lambda: exported,
                            validate=lambda: verdict(s, judge, env, lambda w: w, "hard", None))
    v = write_results(world, tmp_path)
    assert v["success"] is None and v["error"] == "KeyError: 'no such event'" and v["judge"] == "hard"
    assert json.loads((tmp_path / "gaia2_verdict.json").read_text())["error"] == v["error"]
    assert rewards(v)["grader_failed"] == 1.0 and rewards(v)["reward"] == 0.0


def test_gaia2_judge_finds_the_task_from_the_spec_root_and_stops_on_billing(email_scenario, tmp_path, monkeypatch):
    """``subagents-bench gaia2-judge`` on a trial whose config names its task relative to the spec's root (where the
    sweep runs harbor), run from another dir: a provider error keeps what the trial had (exit 1), a billing error
    stops at once (exit 3), a judge that answers rewrites the verdict and the rewards (exit 0)."""
    sj, exported = email_scenario
    (tmp_path / "tasks").symlink_to(TASKS, target_is_directory=True)
    trial = tmp_path / "jobs" / "g__r1__single_baseline" / f"gaia2-time__{EMAIL}__abc"
    (trial / "agent").mkdir(parents=True)
    (trial / "config.json").write_text(json.dumps({"task": {"path": f"tasks/gaia2-time__{EMAIL}"}}))
    hard = {"version": 1, "judge": "hard", "judge_model": None, "success": False, "error": None,
            "scenario_id": exported["scenario_id"]}
    result = {"verifier_result": {"rewards": {"reward": 0.0}}}
    (trial / "result.json").write_text(json.dumps(result))
    (trial / "agent" / "gaia2_events.json").write_text(json.dumps(exported))
    (trial / "agent" / "gaia2_verdict.json").write_text(json.dumps(hard))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    spec = sweep.Spec(name="g", root=tmp_path, dataset=None, dataset_path=tmp_path / "tasks", platform=None,
                      tasks=[f"gaia2-time__{EMAIL}"], rounds=1, order_seed=0, n_concurrent=1, timeout_multiplier=1.0,
                      extra_args=[], jobs_dir=tmp_path / "jobs", configs={}, raw={}, environment="gaia2",
                      writer=ModelConfig("judge/model"))
    engines: list[Engine] = []

    def client(error):
        def make(model):
            assert model.model == "judge/model" and model.temperature == 0.0
            engines.append(Engine(error))
            return engines[-1]
        return make

    monkeypatch.setattr(sweep, "ChatClient", client(ProviderError("503 retries exhausted", status=503)))
    assert sweep.gaia2_judge(spec) == 1 and engines[-1].n_calls == 1
    assert json.loads((trial / "agent" / "gaia2_verdict.json").read_text()) == hard
    assert json.loads((trial / "result.json").read_text()) == result
    monkeypatch.setattr(sweep, "ChatClient", client(BillingError("402 insufficient balance", status=402)))
    assert sweep.gaia2_judge(spec) == 3 and engines[-1].n_calls == 1
    assert json.loads((trial / "agent" / "gaia2_verdict.json").read_text()) == hard
    monkeypatch.setattr(sweep, "ChatClient", client(None))
    assert sweep.gaia2_judge(spec) == 0 and engines[-1].n_calls > 0
    v = json.loads((trial / "agent" / "gaia2_verdict.json").read_text())
    assert (v["judge"], v["judge_model"], v["success"]) == ("llm", "judge/model", True)
    assert json.loads((trial / "agent" / "gaia2_verdict_hard.json").read_text()) == hard
    rewards = json.loads((trial / "result.json").read_text())["verifier_result"]["rewards"]
    assert rewards["reward"] == 1.0 and rewards["reward_hard"] == 0.0 and rewards["grader_failed"] == 0.0
    assert json.loads((trial / "verifier" / "eval.json").read_text())["subtasks"][0]["resolved"] is True


def test_an_empty_argument_is_judged_as_given(email_scenario):
    """A session's call with "" for an argument that is not optional (a search for "", as a session made): ARE's
    import of a trace refuses it, so the saved events would not judge again; ours keeps it, and the verdict is the
    one without the call (a read the judge does not compare)."""
    from are.simulation.data_handler.importer import JsonScenarioImporter
    from subagents_bench.gaia2.judge import completed_events, judge_events
    sj, exported = email_scenario
    out = copy.deepcopy(exported)
    (email,) = calls(out, "send_email")
    search = copy.deepcopy(email)
    search["event_id"] = "Event-AGENT-search-empty"
    search["action"].update(action_id="search-empty", function="search_emails", operation_type="READ",
                            args=[{"name": "query", "value": "", "value_type": "str"},
                                  {"name": "folder_name", "value": None, "value_type": "Optional[str]"}])
    out["events"].insert(out["events"].index(email), search)
    apps = {a["name"]: a["class_name"] for a in json.loads(sj)["apps"]}
    with pytest.raises(ValueError, match="cannot be None or empty"):
        JsonScenarioImporter.map_event(search, apps)
    (got,) = [e for e in completed_events(sj, out) if e.event_id == search["event_id"]]
    assert got.action.args == {"query": "", "folder_name": None}
    v, before = judge_events(sj, out), judge_events(sj, exported)
    assert v["error"] is None and v["success"] is True
    assert {k: x for k, x in v.items() if k != "judged_at"} == {k: x for k, x in before.items() if k != "judged_at"}


# -- turns ----------------------------------------------------------------------------------------


def later_turn_env_ids(w) -> set[str]:
    """The ids of the scenario's ENV events after turn 0 (scheduled once their turn starts)."""
    from are.simulation.types import EventType
    return {e.event_id for e in w.scenario.events
            if e.event_type == EventType.ENV and w.scenario.event_id_to_turn_idx.get(e.event_id, 0) > 0}


def turn_conditions(w) -> list[str]:
    """The turn conditions queued, between ticks (a tick takes a condition out of the queue to check it)."""
    with w.lock:
        return [e.event_id for e in w.env.event_queue.list_view() if e.event_id.startswith("condition_turn_")]


@pytest.mark.parametrize("name,nb_turns,n_failed", [(TWO_TURNS, 2, 0), (THREE_TURNS, 3, 2)])
def test_two_messages_to_the_user_in_one_tick_start_the_next_turns(name, nb_turns, n_failed):
    """ARE's turn condition wants exactly k messages to the user, checked once per tick: two within one tick
    skipped turn 1 (and every turn after it) for good, so its events never came and the world stayed pending."""
    w = started(name)
    try:
        assert w.scenario.nb_turns == nb_turns and [c.split("-")[0] for c in turn_conditions(w)] == ["condition_turn_1"]
        assert wait_until(lambda: w.world_time() - w.start_time >= 1.2, 5)
        with w.lock:  # no tick between them
            w.send_to_user("Here is what I found.")
            w.send_to_user("And one more thing.")
        assert wait_until(lambda: not turn_conditions(w), 5), turn_conditions(w)
        queued = {e.event_id for e in w.env.event_queue.list_view()}
        assert later_turn_env_ids(w) and later_turn_env_ids(w) <= queued and w.pending()
        # every later turn's trigger ran: turn 0 of TWO_TURNS is the one message, so it passes; THREE_TURNS' turns
        # 0 and 1 had work the agent never did
        failures = w.scenario._sb_turn_failures
        assert len(failures) == n_failed and all(" failed the hard checks at " in f for f in failures)
    finally:
        w.stop()


def test_a_turn_trigger_error_is_recorded_and_the_world_goes_on():
    """A trigger that raised inside ARE's tick ended its event loop with the world paused: the clock stopped, the
    turn's events never came, pending() went False, and nothing was recorded."""
    w = started(TWO_TURNS)
    try:
        def broken(env, turn_idx):
            raise RuntimeError("the trigger broke")

        w.trigger.trigger_condition = broken
        w.send_to_user("Here is what I found.")
        assert wait_until(lambda: not turn_conditions(w), 5), turn_conditions(w)
        assert w.scenario._sb_turn_failures and \
            w.scenario._sb_turn_failures[0].startswith("turn 1: the hard checks raised at +") and \
            w.scenario._sb_turn_failures[0].endswith("RuntimeError: the trigger broke")
        t = w.world_time()
        assert wait_until(lambda: w.world_time() >= t + 1.0, 3) and w.env.thread.is_alive()
        assert later_turn_env_ids(w) <= {e.event_id for e in w.env.event_queue.list_view()} and w.pending()
    finally:
        w.stop()


def test_an_extra_message_to_the_user_splits_gaia2s_turns():
    """Gaia2's judge ends a turn at each message to the user (its one extra message allowed only ever helps the
    last turn): the oracle's run with one more message right after turn 0's passes turn 0 and fails turn 1, whose
    events are now that message alone."""
    from subagents_bench.gaia2.judge import judge_events
    from subagents_bench.gaia2.tasks import load_scenario_json
    sj = load_scenario_json(real_task(TWO_TURNS))
    exported = oracle_export(sj)
    assert judge_events(sj, exported)["success"] is True
    first = calls(exported, "send_message_to_user")[0]
    extra = copy.deepcopy(first)
    extra["event_id"] += "-extra"
    extra["action"]["action_id"] += "-extra"
    extra["event_time"] += 0.5
    extra["action"]["args"] = [{"name": "content", "value": "And one more thing.", "value_type": "str"}]
    exported["events"].insert(exported["events"].index(first) + 1, extra)
    v = judge_events(sj, exported)
    assert v["success"] is False and [t["success"] for t in v["turns"]] == [True, False]
    assert "counters do not match" in v["rationale"]


# -- notifications --------------------------------------------------------------------------------


def test_a_notification_on_its_way_is_never_idle_and_stop_keeps_the_last():
    """The orchestrator ends a session idle when ``n_notes()`` has not grown and then ``pending()`` is False. Once the
    scenario's email fires (+30 s), its notification sat in ARE's queue until the router's next pass (up to
    NOTE_POLL_SEC) while both said idle. Sampled every ~2 ms in the orchestrator's order around the email, no sample
    is idle; then, deterministically: a notification in ARE's queue is pending, one the router moves between
    ``n_notes()`` and ``pending()`` is pending, and one queued after the router's last pass reaches ``notes`` at
    ``stop()``."""
    from subagents_bench.gaia2.world import NOT_NOTES
    w = started(EMAIL)
    t0 = w.wall(w.start_time)
    samples = []
    try:
        assert w.pending() and w.n_notes() == 0
        assert wait_until(lambda: time.time() >= t0 + 29.0, 40)
        while time.time() < t0 + 31.0:
            n, p = w.n_notes(), w.pending()
            queued = sum(m.message_type.value not in NOT_NOTES
                         for m in w.env.notification_system.message_queue.list_view())
            samples.append((round(time.time() - t0, 3), n, p, queued))
            time.sleep(0.002)
        idle = [s for s in samples if s[1] == 0 and not s[2]]
        assert not idle, f"{len(idle)} idle samples of {len(samples)}: {idle[:5]}"
        assert [n.text for n in w.notes] == ["EmailClientV2: New email received from nia.aljabri@gaia2mail.com"]
        assert w.n_notes() == 1 and not w.pending()  # nothing else to come in a one-turn scenario
        with w.lock:  # the router waits meanwhile
            w.env.notification_system.message_queue.put(notification(w, "Emails: queued"))
            assert w.pending() and w.n_notes() == 1
            w._drain(everything=False)  # the router's pass, between a reader's n_notes() and pending()
            assert w.pending()
        assert w.n_notes() == 2 and not w.pending()
        w._stopping.set()  # the router's last pass is over
        w._router.join(timeout=5)
        w.env.notification_system.message_queue.put(notification(w, "Emails: last"))
    finally:
        w.stop()
    assert [n.text for n in w.notes[-2:]] == ["Emails: queued", "Emails: last"]
    assert not any(m.message_type.value not in NOT_NOTES for m in w.env.notification_system.message_queue.list_view())


def test_gaia2_judge_uses_the_judge_model_then_the_specs_judge_then_the_writer(email_scenario, tmp_path, monkeypatch):
    """``gaia2-judge --judge-model`` judges with that model, else with the spec's ``judge`` (a model file, loaded
    with the spec), else with the writer model; always at temperature 0, and the verdict names the model."""
    sj, exported = email_scenario
    (tmp_path / "tasks").symlink_to(TASKS, target_is_directory=True)
    trial = tmp_path / "jobs" / "g__r1__single_baseline" / f"gaia2-time__{EMAIL}__abc"
    (trial / "agent").mkdir(parents=True)
    (trial / "config.json").write_text(json.dumps({"task": {"path": f"tasks/gaia2-time__{EMAIL}"}}))
    (trial / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 0.0}}}))
    (trial / "agent" / "gaia2_events.json").write_text(json.dumps(exported))
    (trial / "agent" / "gaia2_verdict.json").write_text(json.dumps(
        {"version": 1, "judge": "hard", "judge_model": None, "success": False, "error": None,
         "scenario_id": exported["scenario_id"]}))
    spec = sweep.Spec(name="g", root=tmp_path, dataset=None, dataset_path=tmp_path / "tasks", platform=None,
                      tasks=[f"gaia2-time__{EMAIL}"], rounds=1, order_seed=0, n_concurrent=1, timeout_multiplier=1.0,
                      extra_args=[], jobs_dir=tmp_path / "jobs", configs={}, raw={}, environment="gaia2",
                      writer=ModelConfig("writer/model"))
    used: list[ModelConfig] = []

    def make(model):
        used.append(model)
        return Engine(None)

    monkeypatch.setattr(sweep, "ChatClient", make)
    assert sweep.gaia2_judge(spec) == 0 and used[-1].model == "writer/model"
    spec.judge = ModelConfig("spec/judge", provider="sail", completion_window="flex", temperature=0.7)
    assert sweep.gaia2_judge(spec, force=True) == 0
    assert (used[-1].model, used[-1].provider, used[-1].completion_window, used[-1].temperature) == \
        ("spec/judge", "sail", "flex", 0.0)
    assert sweep.gaia2_judge(spec) == 0 and len(used) == 3  # already judged by this model: no call (a client is made)
    assert sweep.gaia2_judge(spec, judge_model=ModelConfig("cli/judge")) == 0 and used[-1].model == "cli/judge"
    v = json.loads((trial / "agent" / "gaia2_verdict.json").read_text())
    assert (v["judge"], v["judge_model"], v["judge_temperature"]) == ("llm", "cli/judge", 0.0)


def test_a_specs_judge_is_a_checked_model_file(tmp_path):
    """The spec's ``judge`` names a model file under the repo; a bad one fails at load, as a condition would."""
    from subagents_bench.config import ConfigError, load_model
    good, bad = tmp_path / "judge.yaml", tmp_path / "bad.yaml"
    good.write_text("model: some/judge\nprovider: sail\ncompletion_window: flex\n")
    bad.write_text("model: some/judge\nprovider: nowhere\n")
    m = load_model(good)
    assert (m.model, m.provider, m.completion_window) == ("some/judge", "sail", "flex")
    with pytest.raises(ConfigError, match="provider"):
        load_model(bad)
    with pytest.raises(ConfigError, match="missing.yaml"):
        load_model(tmp_path / "missing.yaml")
    assert sweep.model_file("judge.yaml", tmp_path) == good.resolve()
