"""A Gaia2 scenario as the agents' world (docs/DESIGN.md, *Gaia2*): Meta's ARE simulator runs in this process in real
time, and its apps' tools are the agents' tools.

The scenario (one of Gaia2's ``time`` split) is prepared as ARE's benchmark runner prepares it (a ``SystemApp``, the
duration, an oracle run whose completed events the judge compares with, the turns), with two differences:

- the clock runs 1:1 with the wall clock from the session's start (``time_increment_in_seconds`` 1) and is never
  paused while a model thinks, so a slow agent is late in the world as it is for the user;
- the turn conditions of multi-turn scenarios (the replies other people send after the agent reports to the user)
  advance on ARE's judge without its LLM checks (counts, ids, datetimes, time windows, causality), which also gives
  the agent's events their oracle ids for later placeholders, as the online judge does; a failed check (or one that
  raised) is recorded and the scenario goes on (the official judge, run afterwards by ``subagents-bench
  gaia2-judge``, fails it there). Turn k starts once the agent has sent at least k messages to the user (ARE's
  condition wants exactly k, checked once per tick: two messages within one tick would skip it for good).

Every agent thread calls the apps through :meth:`Gaia2World.run`, under one lock that ARE's own tick also takes (its
apps are not thread-safe). ARE's notifications (new emails, messages, calendar invites, ...) are drained by one router
thread into :attr:`Gaia2World.notes`, which the orchestrator receives between its steps (its ``wait`` wakes when one
arrives). The user channel is ARE's ``AgentUserInterface.send_message_to_user``: the orchestrator's ``reply`` to the
task (message #1, the session's one message besides the apps' notifications) goes there (:meth:`send_to_user`).

Locks: ``lock`` (the apps, ARE's tick and queues) is taken before ``cv`` (the notes), never the other way round, and
neither is held while the listeners run (they take the orchestrator's own lock, which it holds while it calls
:meth:`Gaia2World.n_notes` and :meth:`Gaia2World.pending`).
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from ..environment import AgentStopped
from ..llm import ToolSpec
from ..tools import ToolOutput, truncate

# The shell tools a condition gives an agent, read as ARE's operation types: edit_file means it may change the
# apps (every tool), any read tool means it may read them (READ tools), none means no app tools.
WRITE_SHELL_TOOLS = ("edit_file",)
# Not the agents' tools: the user channel (``reply`` to #1 sends there), reading the user's messages (the
# harness delivers them), and ARE's own waiting, which jumps the world's clock ahead (the harness has ``wait``).
EXCLUDED_APPS = ("AgentUserInterface",)
EXCLUDED_TOOLS = ("SystemApp__wait_for_notification",)
# The apps' clock: the agent's tool that reads the world's time (interactive.apps_clock false leaves it out)
APPS_CLOCK_TOOL = "SystemApp__get_current_time"
NOTE_POLL_SEC = 0.25
# Gaia2's time scenarios run 420 s (ARE's MAX_TIME_SCENARIO_DURATION; the last event of the split is at 302 s): the
# world runs at least that long, and longer for a longer session
MAX_DURATION_SEC = 420.0
# ARE notification verbosity (VerbosityLevel): low, user messages only; medium (Gaia2's default): new emails,
# messages, calendar invites by others, order and ride changes; high: also catalogue and listing updates.
VERBOSITIES = ("low", "medium", "high")
# ARE's messages (MessageType values) that are not notifications: the task's user message (the harness delivers it
# as message #1) and the end of the event loop
NOT_NOTES = ("USER_MESSAGE", "ENVIRONMENT_STOP")
TURN_FAILED = "turn {turn} failed the hard checks at {at}: {why}"
TURN_ERROR = "turn {turn}: the hard checks raised at {at}: {why}"


@dataclass(frozen=True)
class Note:
    """A notification from the apps: when it reached the world (wall clock and ARE epoch), its kind and text."""

    t: float
    world_time: float
    kind: str
    text: str


def _quiet() -> None:
    """ARE logs every tool call and tick at INFO/WARNING; keep harbor's output readable."""
    for name in ("are", "are.simulation", "LiteLLM", "litellm"):
        logging.getLogger(name).setLevel(logging.ERROR)


def _json_type(arg_type: str) -> dict[str, Any]:
    """A JSON-schema type for ARE's argument type string (``str``, ``int | None``, ``list[str]``, ``dict[str, Any]``)."""
    parts = [p.strip() for p in str(arg_type).split("|") if p.strip() and p.strip() != "None"]
    out = []
    for p in parts:
        base = p.split("[", 1)[0].strip().lower()
        if base == "list":
            inner = p[p.find("[") + 1:p.rfind("]")] if "[" in p else ""
            out.append({"type": "array", **({"items": _json_type(inner)} if inner.strip() else {})})
        else:
            t = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "dict": "object"}.get(base)
            out.append({"type": t} if t else {})
    if not out:
        return {}
    if len(out) == 1:
        return out[0]
    return {"anyOf": out} if all(out) else {}


def tool_spec(tool: Any) -> ToolSpec:
    """An ARE ``AppTool`` as a tool definition: its own description (with what it returns) and arguments."""
    props: dict[str, Any] = {}
    required = []
    for a in tool.args:
        p = dict(_json_type(a.arg_type))
        desc = (a.description or "").strip()
        if a.has_default:
            desc = f"{desc} (default: {a.default!r})".strip()
        else:
            required.append(a.name)
        if desc:
            p["description"] = desc
        props[a.name] = p
    desc = (tool._public_description or tool.function_description or "").strip()
    ret = (tool.return_description or "").strip()
    if ret:
        desc = f"{desc}\nReturns: {ret}"
    return ToolSpec(tool._public_name or tool.name, f"Acts on app {tool.app_name}: {desc}",
                    {"type": "object", "properties": props, "required": required})


class _NoLLM:
    """The engine of a judge whose LLM checks are off; never called."""

    def __call__(self, messages: Any, **kwargs: Any) -> tuple[str, None]:
        raise RuntimeError("the hard-check judge called its LLM engine")


def hard_judge_config() -> Any:
    """ARE's judge with every LLM check off: tool-call counts, ids, recipients, datetimes, time windows, causality."""
    from are.simulation.validation.configs import ScriptedGraphPerEventJudgeConfig
    return ScriptedGraphPerEventJudgeConfig(engine=_NoLLM())


def load_scenario(scenario_json: str | bytes) -> Any:
    """The benchmark scenario of a Gaia2 row's JSON (every app kept, no completed events)."""
    _quiet()
    from are.simulation.data_handler.importer import JsonScenarioImporter
    scenario, _, _ = JsonScenarioImporter().import_from_json_to_benchmark(scenario_json, load_completed_events=False)
    return scenario


def turn_condition(trigger_condition: Callable[[Any, int], tuple[bool, dict[str, str]]], turn_idx: int,
                   scenario_id: str) -> Callable[[Any], bool]:
    """ARE's ``turn_condition_wrapper`` (the condition that starts turn ``turn_idx``), except that it holds once the
    agent has sent at least ``turn_idx`` messages to the user, not exactly that many: it is checked once per tick, so
    two messages within one tick would otherwise skip the turn, and the turns after it, for good. As in ARE: the
    world is paused while ``trigger_condition`` runs, and the agent's events take the oracle ids it matched them to
    (for later placeholders). ``trigger_condition`` saying not to move on would stop the world, as in ARE, but
    :func:`prepare`'s ``advance`` never does: it records a failed (or raised) check in ``turn_failures`` and the
    scenario goes on."""
    from are.simulation.scenarios.utils.turn_conditions import is_send_message_to_user

    def wrapped_condition(env: Any) -> bool:
        if sum(1 for e in env.event_log.list_view() if is_send_message_to_user(e)) < turn_idx:
            return False
        env.pause()
        move_on, ids = trigger_condition(env, turn_idx)
        for e in env.event_log.list_view():
            if not e.failed() and e.event_id in ids:
                e.event_id = ids[e.event_id]
        env.resume()
        if not move_on:
            env.stop()
        return True

    # ARE names the condition after its turn and scenario, and reads both back from the name (condition_from_name)
    wrapped_condition.__name__ = f"wrapped_condition__turn_idx_{turn_idx}__scenario_id_{scenario_id}"
    return wrapped_condition


def prepare(scenario: Any, judge_config: Any, duration: float, trigger_config: Any = None) -> tuple[Any, Any]:
    """ARE's ``preprocess_scenario`` for a live agent judged offline: a ``SystemApp``, the duration, the oracle run
    (the judge's reference), the judge, and the turns. With ``trigger_config`` the turns advance on a judge of that
    config (its verdict and matches, like the online judge, but a failure, or an error of the judge, does not stop
    the world: the condition records it and moves on); without, they advance as soon as the agent reports to the
    user. Turn k's condition is :func:`turn_condition`. Returns (judge, trigger judge); the trigger's failures are in
    ``scenario._sb_turn_failures``."""
    _quiet()
    from are.simulation.apps import SystemApp
    from are.simulation.data_handler.models import ExportedApp
    from are.simulation.environment import Environment, EnvironmentConfig
    from are.simulation.scenarios.utils.turn_conditions import is_send_message_to_user
    from are.simulation.types import ConditionCheckEvent, OracleEvent
    from are.simulation.validation import JudgeFactory

    if scenario.serialized_apps and "SystemApp" not in [a.name for a in scenario.serialized_apps]:
        scenario.serialized_apps.append(ExportedApp(name="SystemApp", class_name="SystemApp", app_state={}))
    if scenario.apps is not None and "SystemApp" not in [a.name for a in scenario.apps]:
        scenario.apps.append(SystemApp())
    scenario.duration = duration
    scenario.time_increment_in_seconds = 1
    scenario.initialize()
    missing = sorted({a.name for a in scenario.serialized_apps or []} - {a.name for a in scenario.apps or []})
    if missing:  # ARE drops an app whose state fails to load (Files: its data could not be fetched) and goes on
        raise ValueError(f"{scenario.scenario_id}: ARE could not load app(s) {', '.join(missing)} (for Files, set "
                         f"DEMO_FS_PATH to a local copy: scripts/get_gaia2.sh)")
    if not any(isinstance(e, OracleEvent) for e in scenario.events):
        raise ValueError(f"{scenario.scenario_id}: no oracle events, nothing to judge")
    env = Environment(EnvironmentConfig(oracle_mode=True, queue_based_loop=True, start_time=scenario.start_time))
    env.run(scenario)
    env.stop()
    log = env.event_log.list_view()
    if any(e.failed() for e in log):
        raise ValueError(f"{scenario.scenario_id}: the oracle run failed: "
                         f"{[e.metadata.exception for e in log if e.failed()]}")
    scenario.soft_reset()
    scenario.oracle_run_event_log = env.event_log.list_view()
    judge = JudgeFactory()(judge_config)
    scenario.judge = judge
    trigger = JudgeFactory()(trigger_config) if trigger_config is not None else None
    failures: list[str] = []
    scenario._sb_turn_failures = failures

    def advance(env: Any, turn_idx: int) -> tuple[bool, dict[str, str]]:
        if trigger is None:
            return True, {}
        at = f"+{env.time_manager.time() - scenario.start_time:.1f}s"
        try:
            ok, matches = trigger.trigger_condition(env, turn_idx)
        except Exception as e:  # noqa: BLE001 - raised in ARE's tick, it would end the event loop with the world paused
            failures.append(TURN_ERROR.format(turn=turn_idx, at=at, why=f"{type(e).__name__}: {e}"[:500]))
            return True, {}
        if not ok:
            failures.append(TURN_FAILED.format(turn=turn_idx, at=at, why=str(trigger.state.last_turn_rationale)[:500]))
        return True, matches

    scenario.initialize_turns(trigger_condition=advance, validation_fn=judge.validate_current_turn,
                              offline_validation=True, is_end_of_turn_event=is_send_message_to_user)
    turns = set()
    for e in scenario.events:  # ARE's turn conditions (condition_turn_<k>), each with ours
        m = re.fullmatch(r"condition_turn_(\d+)-CHECK_\d+", e.event_id)
        if isinstance(e, ConditionCheckEvent) and m:
            e.action.function = turn_condition(advance, int(m.group(1)), scenario.scenario_id)
            turns.add(int(m.group(1)))
    if turns != set(range(1, scenario.nb_turns)):
        raise ValueError(f"{scenario.scenario_id}: turn conditions {sorted(turns)} for {scenario.nb_turns} turns")
    judge.initialize_state(scenario)
    if trigger is not None:
        trigger.initialize_state(scenario)
    return judge, trigger


def task_text(scenario: Any) -> str:
    """The user's task: the content of the scenario's first USER message."""
    from are.simulation.types import EventType
    users = sorted((e for e in scenario.events if e.event_type == EventType.USER),
                   key=lambda e: e.event_relative_time or 0.0)
    for e in users:
        args = e.action.args if e.action is not None else {}
        if "content" in args:
            return str(args["content"])
    raise ValueError(f"{scenario.scenario_id}: no user message")


class Gaia2World:
    """One Gaia2 scenario, prepared and ready to start; see the module docstring. ``world`` marks it for the
    orchestrator and subagents (app tools instead of the container's)."""

    world = "gaia2"

    def __init__(self, scenario_json: str | bytes, duration: float, verbosity: str = "medium",
                 max_output_chars: int = 12000, judge_config: Any = None):
        if verbosity not in VERBOSITIES:
            raise ValueError(f"verbosity {verbosity!r} is not one of {', '.join(VERBOSITIES)}")
        self.scenario = load_scenario(scenario_json)
        self.scenario_id = self.scenario.scenario_id
        self.judge, self.trigger = prepare(self.scenario, judge_config or hard_judge_config(), duration,
                                           hard_judge_config())
        self.verbosity = verbosity
        self.max_output_chars = max_output_chars
        self.task = task_text(self.scenario)
        self.start_time = float(self.scenario.start_time)
        self.stop_event = threading.Event()  # the orchestrator replaces it with the recorder's
        self.lock = threading.RLock()
        self.cv = threading.Condition()
        self.notes: list[Note] = []
        self._counted = 0  # len(notes) when n_notes() or notes_after() last read it
        self.listeners: list[Callable[[], None]] = []
        self.env: Any = None
        self.offset = 0.0  # wall time - world time, set at start
        self.t_start: float | None = None
        self.t_stop: float | None = None
        self.n_tool_errors = 0
        self._router: threading.Thread | None = None
        self._stopping = threading.Event()
        self.tools = {t.name: t for t in self.scenario.get_tools()
                      if t.app_name not in EXCLUDED_APPS and t.name not in EXCLUDED_TOOLS}
        self.read_tools = sorted(n for n, t in self.tools.items() if not t.write_operation)
        self.write_tools = sorted(n for n, t in self.tools.items() if t.write_operation)

    # -- what the scenario holds ------------------------------------------------------------

    def info(self) -> dict[str, Any]:
        from are.simulation.types import EventType, OracleEvent
        events = self.scenario.events
        return {"scenario_id": self.scenario_id, "world_start": self.start_time, "nb_turns": self.scenario.nb_turns,
                "n_env_events": sum(e.event_type == EventType.ENV for e in events),
                "n_oracle_events": sum(isinstance(e, OracleEvent) for e in events),
                "n_read_tools": len(self.read_tools), "n_write_tools": len(self.write_tools),
                "verbosity": self.verbosity}

    # -- tools ------------------------------------------------------------------------------

    def tool_names(self, shell_tools: list[str] | tuple[str, ...]) -> list[str]:
        """The app tools for an agent given ``shell_tools``: every tool with edit_file, the READ tools with any
        other, none with none. ``Shopping__get_all_discount_codes`` has no operation type in ARE: it reads."""
        if not shell_tools:
            return []
        if set(WRITE_SHELL_TOOLS) & set(shell_tools):
            return self.read_tools + self.write_tools
        return list(self.read_tools)

    def specs(self, names: list[str]) -> list[ToolSpec]:
        return [tool_spec(self.tools[n]) for n in names]

    def run(self, name: str, args: dict[str, Any]) -> ToolOutput:
        """Call app tool ``name`` (logged by ARE as the agent's event, at the world's time); its result as text, or
        the error it raised (an error the model sees, logged by ARE as a failed event the judge ignores)."""
        if self.stop_event.is_set():
            raise AgentStopped("episode stopped")
        tool = self.tools.get(name)
        if tool is None:
            return ToolOutput(f"[error] unknown tool {name!r}", True)
        if not isinstance(args, dict):
            return ToolOutput("[error] the arguments must be a JSON object", True)
        known = {a.name for a in tool.args}
        extra = sorted(set(args) - known)
        if extra:
            return ToolOutput(f"[error] unknown argument(s) {extra} for {name}; it takes {sorted(known)}", True)
        try:
            with self.lock:
                result = tool(**args)
        except AgentStopped:
            raise
        except Exception as e:  # noqa: BLE001 - every app error is the model's to see
            self.n_tool_errors += 1
            text = f"[error] {type(e).__name__}: {e}"
            return ToolOutput(truncate(text, self.max_output_chars), True, output_chars=len(text))
        text = "None" if result is None else str(result)
        return ToolOutput(truncate(text, self.max_output_chars), output_chars=len(text))

    def send_to_user(self, text: str) -> None:
        """The agent's message to Gaia2's user (``AgentUserInterface.send_message_to_user``, a turn boundary)."""
        if self.stop_event.is_set():
            raise AgentStopped("episode stopped")
        aui = self.env.get_app("AgentUserInterface")
        with self.lock:
            aui.send_message_to_user(content=text)

    # -- running ------------------------------------------------------------------------------

    def start(self) -> None:
        """Start the world's clock now (the session's start) and the notification router."""
        from are.simulation.environment import Environment, EnvironmentConfig
        from are.simulation.notification_system import VerboseNotificationSystem, VerbosityLevel
        level = {"low": VerbosityLevel.LOW, "medium": VerbosityLevel.MEDIUM, "high": VerbosityLevel.HIGH}
        env = Environment(EnvironmentConfig(start_time=self.start_time, duration=self.scenario.duration,
                                            time_increment_in_seconds=1, verbose=False),
                          notification_system=VerboseNotificationSystem(level[self.verbosity]))
        tick = env.tick

        def locked_tick(*args: Any, **kwargs: Any) -> Any:  # the apps' state is not thread-safe
            with self.lock:
                return tick(*args, **kwargs)

        env.tick = locked_tick
        self.env = env
        self.t_start = time.time()
        env.run(self.scenario, wait_for_end=False)
        self.offset = time.time() - env.time_manager.time()
        env.get_app("AgentUserInterface").wait_for_user_response = False
        self._router = threading.Thread(target=self._route, name="gaia2-notes", daemon=True)
        self._router.start()

    def wall(self, world_time: float) -> float:
        """The wall-clock time of a world (ARE epoch) time."""
        return world_time + self.offset

    def world_time(self) -> float:
        return self.env.time_manager.time() if self.env is not None else self.start_time

    def _route(self) -> None:
        """Every ``NOTE_POLL_SEC``, drain ARE's notification queue into ``notes`` (:meth:`_drain`) and wake the
        listeners (holding neither lock)."""
        while not self._stopping.is_set():
            if self._drain(everything=False):
                for f in list(self.listeners):
                    f()
            self._stopping.wait(NOTE_POLL_SEC)

    def _drain(self, everything: bool) -> int:
        """Move ARE's queued notifications that are due (``everything``: all of them) into ``notes``, as ARE's one
        consumer of its queue; returns how many. Under ``lock``, so a notification is always in exactly one of
        ARE's queue and ``notes`` for :meth:`pending` and :meth:`n_notes`. The task's own user message is skipped:
        the harness delivers it as message #1."""
        with self.lock:
            try:
                t = datetime.max.replace(tzinfo=timezone.utc) if everything else \
                    datetime.fromtimestamp(self.env.time_manager.time(), tz=timezone.utc)
                msgs = self.env.notification_system.message_queue.get_by_timestamp(t)
            except Exception:  # noqa: BLE001 - the queue is gone once the world stopped
                msgs = []
            new = [Note(self.wall(m.timestamp.timestamp()), m.timestamp.timestamp(), m.message_type.value,
                        str(m.message)) for m in msgs if m.message_type.value not in NOT_NOTES]
            if new:
                with self.cv:
                    self.notes.extend(new)
                    self.cv.notify_all()
        return len(new)

    def n_notes(self) -> int:
        with self.cv:
            self._counted = len(self.notes)
            return self._counted

    def notes_after(self, k: int) -> list[Note]:
        with self.cv:
            self._counted = len(self.notes)
            return self.notes[k:]

    def pending(self) -> bool:
        """Whether the scenario may still send something the reader of :meth:`n_notes` has not counted: an event of
        its own queued for later (the ENV events still to come, or the condition of a later turn, which waits for
        the agent's message to the user), a notification ARE has queued and the router not yet moved to ``notes``,
        or a note added since :meth:`n_notes` or :meth:`notes_after` last read them (one the router moves between
        a reader's ``n_notes()`` and ``pending()``). An event that fires puts its notification in ARE's queue
        within the same locked tick, so a notification is never in none of these places."""
        from are.simulation.types import OracleEvent, StopEvent
        if self.env is None or self.t_stop is not None:
            return False
        with self.lock:
            if any(not isinstance(e, (OracleEvent, StopEvent)) for e in self.env.event_queue.list_view()):
                return True
            if any(m.message_type.value not in NOT_NOTES
                   for m in self.env.notification_system.message_queue.list_view()):
                return True
            with self.cv:
                return len(self.notes) > self._counted

    def stop(self) -> None:
        """Stop the clock and the router (idempotent), then move what ARE queued after the router's last pass to
        ``notes``; the event log stays for the judge."""
        if self.env is None or self.t_stop is not None:
            return
        self.t_stop = time.time()
        self._stopping.set()
        try:
            self.env.stop()
            if self.env.thread is not None:  # its loop ends within a tick (1 s)
                self.env.thread.join(timeout=10)
        except Exception:  # noqa: BLE001 - stopping is best effort; the event log is read either way
            pass
        if self._router is not None:
            self._router.join(timeout=5)
        self._drain(everything=True)

    # -- judging ------------------------------------------------------------------------------

    def events(self) -> list[Any]:
        """The completed events the judge reads (validation events have functions and are left out)."""
        from are.simulation.types import EventType
        return [e for e in self.env.event_log.list_view() if e.event_type != EventType.VALIDATION]

    def export_events(self) -> dict[str, Any]:
        """The run's completed events as ARE exports them (``gaia2_events.json``), for judging again offline."""
        from are.simulation.data_handler.exporter import JsonScenarioExporter
        return {"version": 1, "scenario_id": self.scenario_id, "world_start": self.start_time,
                "session_t0": self.wall(self.start_time), "offset": self.offset,
                "duration": self.scenario.duration, "verbosity": self.verbosity,
                "turn_failures": list(self.scenario._sb_turn_failures),
                "events": [JsonScenarioExporter.convert_completed_event(e).model_dump(mode="json")
                           for e in self.events()]}

    def hurry_up(self) -> Any:
        """The hurry-up's rule over this world (``interactive.hurry_when_due``;
        :class:`~subagents_bench.gaia2.due.HurryUp`): its judge (only read), its event log (read under ``lock``) and its
        clock. Once started."""
        from .due import HurryUp
        return HurryUp(self.judge, self.events, self.world_time, self.lock)

    def validate(self) -> dict[str, Any]:
        """This world's judge over its own event log (the hard checks unless built with another config)."""
        from are.simulation.environment import Environment
        from are.simulation.types import EventLog
        env = Environment()
        env.event_log = EventLog.from_list_view(self.events())
        return verdict(self.scenario, self.judge, env, self.wall, "hard", None)


def verdict(scenario: Any, judge: Any, env: Any, wall: Callable[[float], float], kind: str,
            model: str | None, raise_errors: tuple[type[BaseException], ...] = ()) -> dict[str, Any]:
    """Judge every turn of ``env``'s event log offline (stopping at the first failed turn) -> ``gaia2_verdict.json``.
    ``matches``: one per oracle action of the agent (the ENV and USER events the judge also holds are not the agent's
    to match), with the agent event the judge paired it with, if any. An error of the judge (ARE's catches its own,
    its LLM engine's included, and fails the turn with the exception attached) is raised if it is one of
    ``raise_errors``, else recorded as ``error`` with ``success`` None: the verdict is unknown, not a failure."""
    from are.simulation.types import EventType
    turns, error = [], None
    nb = scenario.nb_turns or 1
    try:
        for _ in range(nb):
            r = judge.validate_current_turn(env)
            if r.exception is not None:
                raise r.exception
            turns.append({"success": r.success, "rationale": None if r.rationale in (None, "None") else r.rationale})
            if not r.success:
                break
    except raise_errors:
        raise
    except Exception as e:  # noqa: BLE001 - a judge error leaves the verdict unknown
        error = f"{type(e).__name__}: {e}"[:2000]
    success = None if error is not None else bool(turns) and all(t["success"] for t in turns) and len(turns) == nb
    st = judge.state
    times = {e.event_id: e.event_time for evs in st.turn_to_oracle_events for e in evs}
    matches = []
    for ti, evs in enumerate(st.turn_to_oracle_events):
        graph = st.turn_to_oracle_graph[ti] if ti < len(st.turn_to_oracle_graph) else {}
        for e in evs:
            if e.event_type != EventType.AGENT:
                continue
            parents = [times[p] for p in graph.get(e.event_id, []) if times.get(p) is not None]
            rel = None if e.event_time is None else e.event_time - max(parents + [st.scenario_start_time])
            idx = getattr(st, "oracle_id_to_agent_idx", {}).get(e.event_id)
            agent = st.agent_events[idx] if idx is not None and idx < len(st.agent_events) else None
            matches.append({"oracle_event_id": e.event_id, "tool": e.tool_name, "turn": ti,
                            "agent_event_id": agent.event_id if agent is not None else None,
                            "agent_t": wall(agent.event_time) if agent is not None and agent.event_time else None,
                            "oracle_rel_sec": rel, "time_checked": rel is not None and rel > 1.0})
    return {"version": 1, "judge": kind, "judge_model": model, "success": success,
            "rationale": next((t["rationale"] for t in turns if not t["success"]), None) if success is False else None,
            "error": error, "n_turns": nb, "turns": turns, "n_oracle_events": len(matches),
            "n_matched": sum(m["agent_event_id"] is not None for m in matches), "matches": matches,
            "turn_failures": list(getattr(scenario, "_sb_turn_failures", [])),
            "judged_at": time.time()}


def env_flags() -> dict[str, str]:
    """What ARE reads from the environment, as this run set it (recorded in the episode)."""
    return {k: os.environ[k] for k in ("DEMO_FS_PATH", "HF_HUB_OFFLINE") if k in os.environ}
