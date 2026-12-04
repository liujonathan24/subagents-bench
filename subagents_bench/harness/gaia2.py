"""Harbor for Gaia2 tasks (docs/DESIGN.md, *Gaia2*): no container, the world in this process.

    harbor run -p ../gaia2-time/tasks -i gaia2-time__universe_27_daamy9 \\
      -a subagents_bench.harness.harbor_agent:OrchestratorAgent \\
      -e subagents_bench.harness.gaia2:NullEnvironment --verifier subagents_bench.harness.gaia2:Gaia2Verifier

The sweep passes those for a spec whose ``harbor.environment`` is ``gaia2``. :class:`NullEnvironment` is harbor's
environment with nothing in it (the trial's dirs are the host's); the orchestrator agent sees a Gaia2 task
(:func:`subagents_bench.gaia2.tasks.is_gaia2_task`) and runs :func:`run_session`: the scenario's world
(:class:`~subagents_bench.gaia2.world.Gaia2World`) prepared from the task dir, the session's messages
(:func:`subagents_bench.gaia2.schedule.schedule`), the interactive orchestrator with the world as its environment,
then the world's events (``gaia2_events.json``) and the hard verdict (``gaia2_verdict.json``) in the trial's
``agent/`` dir. :class:`Gaia2Verifier` turns the verdict into harbor's rewards and a SWE-sweep-shaped
``verifier/eval.json`` (one subtask, the scenario), so the analysis reads Gaia2 trials as it reads SWE-sweep's.
:class:`Gaia2OracleAgent` is preflight's oracle: it replays each scenario's reference actions and judges them.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.models.verifier.result import VerifierResult
from harbor.verifier.base import BaseVerifier

from .. import __version__
from ..gaia2.judge import EVENTS_FILE, HARD_VERDICT_FILE, VERDICT_FILE, eval_json, oracle_verdict, rewards

ENVIRONMENT = "subagents_bench.harness.gaia2:NullEnvironment"
VERIFIER = "subagents_bench.harness.gaia2:Gaia2Verifier"
ORACLE_AGENT = "subagents_bench.harness.gaia2:Gaia2OracleAgent"
WORKDIR = "/"  # no container: the tool context's directory is never used


class NullEnvironment(BaseEnvironment):
    """Harbor's environment with nothing in it: the agent never runs a command, and the trial's log dirs are the
    host's own (``mounted``), so nothing is uploaded or downloaded."""

    @staticmethod
    def type() -> str:
        return "gaia2-null"

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(mounted=True)

    def _validate_definition(self) -> None:
        pass

    async def start(self, force_build: bool) -> None:
        pass

    async def stop(self, delete: bool) -> None:
        pass

    async def upload_file(self, source_path: Any, target_path: Any) -> None:
        pass

    async def upload_dir(self, source_dir: Any, target_dir: Any) -> None:
        pass

    async def download_file(self, source_path: Any, target_path: Any) -> None:
        pass

    async def download_dir(self, source_dir: Any, target_dir: Any) -> None:
        pass

    async def exec(self, command: str, cwd: Any = None, env: Any = None, timeout_sec: Any = None,
                   user: Any = None) -> ExecResult:
        return ExecResult(stdout="", stderr="", return_code=0)


class Gaia2Verifier(BaseVerifier):
    """The reward is the verdict the session wrote (``agent/gaia2_verdict.json``)."""

    async def verify(self) -> VerifierResult:
        try:
            v = json.loads((self.trial_paths.agent_dir / VERDICT_FILE).read_text())
        except (OSError, ValueError):
            v = None
        scenario_id = v.get("scenario_id") if isinstance(v, dict) else None
        if scenario_id is None:
            try:
                from ..gaia2.tasks import load_meta
                scenario_id = load_meta(self.task.task_dir)["scenario_id"]
            except Exception:  # noqa: BLE001 - the subtask id is a label; the reward does not need it
                pass
        r = rewards(v if isinstance(v, dict) else None)
        self.trial_paths.verifier_dir.mkdir(parents=True, exist_ok=True)
        (self.trial_paths.verifier_dir / "eval.json").write_text(json.dumps(eval_json(scenario_id, v), indent=2) + "\n")
        (self.trial_paths.verifier_dir / "reward.json").write_text(json.dumps(r) + "\n")
        return VerifierResult(rewards=r)


def make_world(config: Any, task_dir: Path) -> Any:
    """The task's world, prepared (oracle run, judge, turns) but not started."""
    from ..gaia2.tasks import load_scenario_json, use_local_filesystem
    from ..gaia2.world import MAX_DURATION_SEC, Gaia2World
    use_local_filesystem(task_dir)
    i = config.interactive
    return Gaia2World(load_scenario_json(task_dir), max(MAX_DURATION_SEC, i.wall_clock_sec + 5.0),
                      verbosity=i.notifications, max_output_chars=config.tools.max_output_chars)


def session_hints(world: Any) -> list:
    """The session's messages: only #1, the scenario's task (:func:`subagents_bench.gaia2.schedule.schedule`)."""
    from ..gaia2.schedule import schedule
    return schedule(world.scenario_id, world.task)


def write_results(world: Any, logs_dir: Path) -> dict[str, Any]:
    """After the session: stop the world (if the session did not), write its events and the hard verdict; returns
    the verdict (one with ``error`` set if judging failed)."""
    import time
    world.stop()
    logs = Path(logs_dir)
    try:
        events = world.export_events()
        (logs / EVENTS_FILE).write_text(json.dumps(events) + "\n")
    except Exception as e:  # noqa: BLE001 - recorded in the verdict; the trial is then a grader failure
        v = {"version": 1, "judge": "hard", "judge_model": None, "success": None, "rationale": None,
             "error": f"exporting the events: {type(e).__name__}: {e}"[:2000], "judged_at": time.time()}
    else:
        try:
            v = world.validate()
        except Exception as e:  # noqa: BLE001
            v = {"version": 1, "judge": "hard", "judge_model": None, "success": None, "rationale": None,
                 "error": f"{type(e).__name__}: {e}"[:2000], "judged_at": time.time()}
    v["scenario_id"] = world.scenario_id
    (logs / VERDICT_FILE).write_text(json.dumps(v, indent=2) + "\n")
    stale = logs / HARD_VERDICT_FILE  # a rerun's: the session's own verdict is the hard one again
    if stale.exists():
        stale.unlink()
    return v


class Gaia2OracleAgent(BaseAgent):
    """Preflight's oracle on a Gaia2 task: ARE's reference actions, replayed without an LLM and judged with the hard
    checks (:func:`subagents_bench.gaia2.judge.oracle_verdict`), written as the session would write its verdict."""

    @staticmethod
    def name() -> str:
        return "gaia2-oracle"

    def version(self) -> str:
        return __version__

    async def setup(self, environment: Any) -> None:
        pass

    async def run(self, instruction: str, environment: Any, context: Any) -> None:
        from ..gaia2.tasks import load_scenario_json, use_local_filesystem
        from .harbor_agent import task_path
        task_dir = task_path(Path(self.logs_dir).parent)

        def replay() -> dict[str, Any]:
            use_local_filesystem(task_dir)
            v = oracle_verdict(load_scenario_json(task_dir))
            from ..gaia2.tasks import load_meta
            v["scenario_id"] = load_meta(task_dir)["scenario_id"]
            return v

        v = await asyncio.to_thread(replay)
        (Path(self.logs_dir) / VERDICT_FILE).write_text(json.dumps(v, indent=2) + "\n")
        context.metadata = {"exit_reason": "oracle", "success": v.get("success")}
