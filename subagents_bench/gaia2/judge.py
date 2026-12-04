"""Judging a Gaia2 session (docs/DESIGN.md, *Gaia2*).

A session writes ``gaia2_events.json`` (its world's completed events, as ARE exports them) and a first verdict,
ARE's judge without its LLM checks (``judge: "hard"``). :func:`judge_events` judges the saved events again offline,
by default with Gaia2's official judge (``GraphPerEventJudgeConfig``: the same hard checks, plus its LLM's checks of
the text the agent wrote, such as an email's content) whose engine is our :class:`ChatEngine` around a
:class:`~subagents_bench.llm.ChatClient` (the sweep's writer model at temperature 0; ARE's LiteLLM engine rewrites
"True"/"False" in replies, and Llama-3.3-70B, its default, is not served here). ``subagents-bench gaia2-judge``
(:func:`subagents_bench.sweep.gaia2_judge`) writes the result as ``gaia2_verdict.json`` (``judge: "llm"``) and keeps
the session's own as ``gaia2_verdict_hard.json``.

:func:`oracle_verdict` replays a scenario's oracle (ARE's reference run, no LLM) and judges it with the hard checks:
the preflight's check that a task's scenario loads and can be solved.
"""

from __future__ import annotations

import json
from typing import Any

from ..llm import Message
from .world import MAX_DURATION_SEC, hard_judge_config, load_scenario, prepare, verdict

EVENTS_FILE = "gaia2_events.json"
VERDICT_FILE = "gaia2_verdict.json"
HARD_VERDICT_FILE = "gaia2_verdict_hard.json"


def rewards(verdict: dict[str, Any] | None) -> dict[str, float]:
    """Harbor's rewards of a verdict (None: none written): ``reward`` and ``n_resolved`` 1 for a success; a verdict
    without a result (none, or the judge failed) is a grader failure, so the sweep reruns the trial."""
    ok = verdict is not None and verdict.get("success") is not None
    success = ok and bool(verdict["success"])
    return {"reward": float(success), "n_resolved": float(success), "visible_ok": 1.0,
            "grader_failed": 0.0 if ok else 1.0, "judge_llm": float(ok and verdict.get("judge") == "llm")}


def eval_json(scenario_id: str | None, verdict: dict[str, Any] | None) -> dict[str, Any]:
    """``verifier/eval.json`` in SWE-sweep's shape: the scenario is the one subtask."""
    resolved = bool(verdict and verdict.get("success"))
    return {"subtasks": [{"subtask_id": scenario_id, "resolved": resolved}] if scenario_id else [],
            "visible_ok": True, "judge": verdict.get("judge") if verdict else None}


class ChatEngine:
    """ARE's judge engine (``engine(messages) -> (text, metadata)``, messages ``[{"role", "content"}]``) over a
    :class:`~subagents_bench.llm.ChatClient`: the system messages become the system prompt."""

    def __init__(self, client: Any):
        self.client = client
        self.n_calls = 0

    def __call__(self, messages: list[dict[str, Any]], stop_sequences: Any = None, **kwargs: Any) -> tuple[str, None]:
        system = "\n\n".join(_text(m.get("content")) for m in messages if m.get("role") == "system")
        rest = [Message("assistant" if m.get("role") == "assistant" else "user", _text(m.get("content")))
                for m in messages if m.get("role") != "system"]
        self.n_calls += 1
        return self.client.complete(system, rest, []).text, None


def _text(content: Any) -> str:
    """A message's content as text (ARE's are strings; a list of parts keeps its text parts)."""
    if isinstance(content, list):
        return "".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    return "" if content is None else str(content)


def llm_judge_config(client: Any) -> Any:
    """Gaia2's official judge (its LLM checks on) with ``client`` as its engine."""
    from are.simulation.validation.configs import GraphPerEventJudgeConfig
    return GraphPerEventJudgeConfig(engine=ChatEngine(client))


def completed_events(scenario_json: str | bytes, exported: dict[str, Any]) -> list[Any]:
    """The completed events of ``gaia2_events.json`` as ARE's ``CompletedEvent`` objects (ARE's own import of a
    trace's completed events, but an argument given as "" or None stays as given: :func:`_map_event`)."""
    from are.simulation.apps import SystemApp
    from are.simulation.apps.agent_user_interface import AgentUserInterface
    from are.simulation.types import CompletedEvent
    apps = {a["name"]: a["class_name"] for a in json.loads(scenario_json)["apps"]}
    apps["SystemApp"] = SystemApp.__name__
    apps["AgentUserInterface"] = AgentUserInterface.__name__
    return [CompletedEvent.from_dict(_map_event(e, apps)) for e in exported["events"]]


def _map_event(event: dict[str, Any], apps: dict[str, str]) -> dict[str, Any]:
    """ARE's import of one exported event (``JsonScenarioImporter.map_event``), with each argument it would refuse
    kept as it was given: "" or None for a type that is not optional, such as a search for "", which ARE's import
    reads as a missing value although the session made the call."""
    from are.simulation.data_handler.importer import JsonScenarioImporter
    from are.simulation.scenarios.scenario import Scenario
    args = (event.get("action") or {}).get("args") or []
    kept = {a["name"]: a["value"] for a in args if a.get("value") in (None, "") and a.get("value_type")
            and not Scenario._type_allows_none(a["value_type"])}
    if not kept:
        return JsonScenarioImporter.map_event(event, apps)
    rest = [a for a in args if a["name"] not in kept]
    mapped = JsonScenarioImporter.map_event({**event, "action": {**event["action"], "args": rest}}, apps)
    parsed = mapped["action"]["args"]
    mapped["action"]["args"] = {a["name"]: kept[a["name"]] if a["name"] in kept else parsed[a["name"]] for a in args}
    return mapped


def judge_events(scenario_json: str | bytes, exported: dict[str, Any], judge_config: Any = None, kind: str = "llm",
                 model: str | None = None, raise_errors: tuple[type[BaseException], ...] = ()) -> dict[str, Any]:
    """The verdict (``gaia2_verdict.json``) of ``judge_config`` (default: the hard checks) on a session's saved
    events; agent times are mapped back to the wall clock with the session's offset. A judge error (its LLM engine's
    included) of a type in ``raise_errors`` is raised; any other is the verdict's ``error``, with ``success`` None
    (:func:`~subagents_bench.gaia2.world.verdict`)."""
    from are.simulation.environment import Environment
    from are.simulation.types import EventLog
    scenario = load_scenario(scenario_json)
    if scenario.scenario_id != exported.get("scenario_id"):
        raise ValueError(f"the events are of {exported.get('scenario_id')!r}, the task of {scenario.scenario_id!r}")
    judge, _ = prepare(scenario, judge_config or hard_judge_config(), float(exported.get("duration") or MAX_DURATION_SEC))
    scenario._sb_turn_failures = list(exported.get("turn_failures") or [])
    env = Environment()
    env.event_log = EventLog.from_list_view(completed_events(scenario_json, exported))
    offset = float(exported.get("offset") or 0.0)
    return verdict(scenario, judge, env, lambda w: w + offset, kind if judge_config is not None else "hard", model,
                   raise_errors)


def oracle_verdict(scenario_json: str | bytes) -> dict[str, Any]:
    """The hard checks on the scenario's oracle run (ARE's reference actions, replayed without an LLM): success
    means the scenario loads, replays and judges in this process."""
    from are.simulation.environment import Environment
    from are.simulation.types import EventLog, EventType
    scenario = load_scenario(scenario_json)
    judge, _ = prepare(scenario, hard_judge_config(), MAX_DURATION_SEC)
    env = Environment()
    env.event_log = EventLog.from_list_view([e for e in scenario.oracle_run_event_log
                                             if e.event_type != EventType.VALIDATION])
    return verdict(scenario, judge, env, lambda w: w, "hard", None)
