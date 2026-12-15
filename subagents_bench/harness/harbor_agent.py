"""Harbor external agent running the orchestrator in a task container.

    SUBAGENTS_BENCH_CONFIG=configs/sail/base.yaml harbor run -d terminal-bench@2.0 -i fix-git \\
      -a subagents_bench.harness.harbor_agent:OrchestratorAgent -e docker

The synchronous orchestrator runs in a worker thread; records go to harbor's ``logs_dir``
(the trial's ``agent/``). With ``interactive`` in the config the episode is a timed session
(:mod:`subagents_bench.interactive`) whose hints come from the task dir harbor runs (its
``tests/swesweep_eval.json``, read here on the host; generated reports from
``$SUBAGENTS_BENCH_HINTS_DIR``); when it ends, the commands its agents left running are killed. A Gaia2 task
(``interactive.world: gaia2``) has no container: its session runs the scenario's world in this process
(:func:`_run_gaia2`, :mod:`subagents_bench.harness.gaia2`). On harbor's cancel (its agent timeout) the agent stops the episode,
waits up to 30 s for the thread, kills every agent command still running in the container
(cancelling a ``docker exec`` client leaves the process running, and the verifier grades the
same container next), removes the arbiter copies and finalizes the episode as ``cancelled``.

With ``interactive.task: connectk`` (docs/CONNECTK.md) the session has no hint schedule. Before it starts, the
agent writes the session's start and deadline by the sandbox's own clock to ``/var/lib/sb`` (the grader counts only
submissions made by then) and starts a CPU sampler there (a ``/proc/stat`` line a second, for the idle CPU share).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.models.agent.context import AgentContext, ModelUsage

from .. import __version__
from ..config import load_config, load_dotenv
from ..environment import HarborEnvironment
from ..gaia2.tasks import is_gaia2_task
from ..hints import HINTS_DIR_ENV, HintError, order_seed, schedule
from ..interactive import InteractiveOrchestrator
from ..llm import ChatClient, LLMError
from ..orchestrator import Orchestrator
from ..records import EpisodeRecorder

REPO_ROOT = Path(__file__).resolve().parents[2]

# Each running command's wrapper wrote its pid, which is also its process group, to
# <state_root>/<agent>/pid_<n> (removed when the command ends): kill those groups.
KILL_SCRIPT = """n=0
for f in {root}/*/pid_*; do
  [ -f "$f" ] || continue
  read -r p < "$f" 2>/dev/null || continue
  case "$p" in ''|*[!0-9]*) continue ;; esac
  kill -KILL -- "-$p" 2>/dev/null && n=$((n + 1))
done
rm -rf -- {root}/arb
echo "__SB_KILLED $n"
"""


# interactive.task connectk: the session's start and deadline by the sandbox clock (DEADLINE_GRACE_SEC late, for
# the time between this command and the session's start), and a CPU sampler outside the agent's process groups
CONNECTK_DIR = "/var/lib/sb"
DEADLINE_GRACE_SEC = 2.0
# copied over the image's copies at the start, so a change to the starter or to submit needs no new image
CONNECTK_ROOT = Path(__file__).resolve().parent.parent / "connectk"
# interactive.connectk_handout -> (files: (path under connectk/, target), paths to remove). handout_v2 is the
# imitation task: its model.py also goes to the fixed-network path that submit loads the weights into.
CONNECTK_HANDOUTS = {
    "handout": ((("handout/train.py", "/workspace/train.py"), ("handout/model.py", "/workspace/model.py"),
                 ("handout/submit", "/usr/local/bin/submit")), ()),
    "handout_v2": ((("handout_v2/gen_data.py", "/workspace/gen_data.py"),
                    ("handout_v2/clone.py", "/workspace/clone.py"), ("handout_v2/bots.json", "/workspace/bots.json"), ("handout_v2/model.py", "/workspace/model.py"),
                    ("handout_v2/model.py", "/usr/local/share/connectk/model.py"),
                    ("handout/submit", "/usr/local/bin/submit")), ("/workspace/train.py",)),
    "handout_v3": ((("handout_v3/gen_data.py", "/workspace/gen_data.py"),
                    ("handout_v3/clone.py", "/workspace/clone.py"), ("handout_v3/bots.json", "/workspace/bots.json"),
                    ("handout_v3/model.py", "/workspace/model.py"),
                    ("handout_v3/model.py", "/usr/local/share/connectk/model.py"),
                    ("handout/submit", "/usr/local/bin/submit")), ("/workspace/train.py",)),
    # the open task: PPO (train.py) and the online imitation tools (imitation/), any method; the grader loads the
    # submitted model.py, so there is no fixed network
    "handout_open": ((("handout_open/train.py", "/workspace/train.py"), ("handout_open/model.py", "/workspace/model.py"),
                      ("handout_open/imitation/gen_data.py", "/workspace/imitation/gen_data.py"),
                      ("handout_open/imitation/clone.py", "/workspace/imitation/clone.py"),
                      ("handout_open/imitation/bots.json", "/workspace/imitation/bots.json"),
                      ("handout_open/imitation/model.py", "/workspace/imitation/model.py"),
                      ("handout/submit", "/usr/local/bin/submit")), ("/usr/local/share/connectk/model.py",)),
}
CONNECTK_START = """set -e
d={d}; mkdir -p "$d/submissions"
t0=$(date +%s.%N)
echo "$t0" > "$d/t0"
awk -v t="$t0" -v w={wall} 'BEGIN {{ printf "%.3f\\n", t + w }}' > "$d/deadline"
setsid nohup sh -c 'while :; do echo "$(date +%s.%N) $(head -n 1 /proc/stat)"; sleep 1; done' \\
  > "$d/cpu.log" 2>&1 < /dev/null &
echo "__SB_CK $(nproc) $t0"
"""


def connectk_start(wall_clock_sec: float) -> str:
    return CONNECTK_START.format(d=CONNECTK_DIR, wall=wall_clock_sec + DEADLINE_GRACE_SEC)


class ProviderUnavailableError(LLMError):
    """Raised after an episode ended with ``provider_error``, so harbor records an exception
    instead of grading an unattempted task (the trial is invalid and is rerun)."""


def kill_script(state_root: str) -> str:
    return KILL_SCRIPT.format(root=shlex.quote(state_root))


def task_path(trial_dir: Path, base: Path | None = None) -> Path | None:
    """The task dir harbor runs, from the trial's ``config.json``; a relative path is relative to harbor's cwd,
    which is ``base`` (default: this process's cwd, as inside harbor; the sweep runs harbor in its spec's root)."""
    try:
        p = Path(json.loads((trial_dir / "config.json").read_text())["task"]["path"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return p if p.is_absolute() else (Path.cwd() if base is None else Path(base)) / p


def task_name(trial_dir: Path) -> str:
    p = task_path(trial_dir)
    return p.name if p is not None else trial_dir.name.rsplit("__", 1)[0]


def sweep_round(trial_dir: Path) -> int | None:
    """The sweep round of a trial, from its job dir ``<sweep>__r<k>__<condition>``; None outside a sweep."""
    m = re.match(r"^.+__r(\d+)__.+$", trial_dir.parent.name)
    return int(m.group(1)) if m else None


class OrchestratorAgent(BaseAgent):
    CANCEL_GRACE_SEC = 30.0
    KILL_TIMEOUT_SEC = 30

    def __init__(self, logs_dir: Path, *args: Any, **kwargs: Any):
        super().__init__(logs_dir, *args, **kwargs)
        load_dotenv(REPO_ROOT / ".env")
        path = os.environ.get("SUBAGENTS_BENCH_CONFIG")
        if not path:
            raise RuntimeError("set SUBAGENTS_BENCH_CONFIG to the condition's YAML config")
        self.config = load_config(path)
        self.client_factory = ChatClient  # tests inject fakes
        self.state_root: str | None = None  # tests keep host-side shell state out of /tmp/.sb
        self.recorder: EpisodeRecorder | None = None

    @staticmethod
    def name() -> str:
        return "subagents-orchestrator"

    def version(self) -> str:
        return __version__

    async def setup(self, environment: Any) -> None:
        pass

    async def run(self, instruction: str, environment: Any, context: AgentContext) -> None:
        trial_dir = Path(self.logs_dir).parent
        path = task_path(trial_dir)
        if path is not None and is_gaia2_task(path):
            return await self._run_gaia2(instruction, path, trial_dir, context)
        env = HarborEnvironment(environment, asyncio.get_running_loop())
        if self.state_root:
            env.state_root = self.state_root
        pwd = await asyncio.to_thread(env.exec, "pwd", 60)
        workdir = pwd.stdout.strip().splitlines()[-1]
        trial_dir = Path(self.logs_dir).parent
        hints = self._hints(trial_dir)
        rec = self.recorder = EpisodeRecorder(self.logs_dir, self.config, task_name=task_name(trial_dir),
                                              trial_name=trial_dir.name)
        if hints is None:
            orch = Orchestrator(self.config, env, rec, workdir, self.client_factory)
        elif self.config.interactive.task == "connectk":
            start = await self._connectk_start(environment)
            rec.update(connectk_start=start)
            orch = InteractiveOrchestrator(self.config, env, rec, workdir, hints, self.client_factory,
                                           cores=start["cores"] or 4)
        else:
            rec.update(hint_order_seed=order_seed(self.config.interactive, sweep_round(trial_dir)))
            orch = InteractiveOrchestrator(self.config, env, rec, workdir, hints, self.client_factory)
        fut = asyncio.ensure_future(asyncio.to_thread(orch.run, instruction))
        cancelled = False
        try:
            await asyncio.shield(fut)
        except asyncio.CancelledError:
            cancelled = True
            rec.stop_event.set()
            await asyncio.wait({fut}, timeout=self.CANCEL_GRACE_SEC)
            kill = await self._kill(environment, env.state_root)
            rec.finalize("cancelled", "cancelled by harbor (agent timeout)")  # a no-op if the thread finalized
            rec.update(cancel_kill=kill)
            raise
        finally:
            if hints is not None and not cancelled:  # stopped background subagents leave commands running
                rec.update(end_kill=await self._kill(environment, env.state_root))
            self._fill_context(context)
        if fut.result() == "billing_error":
            raise rec.failure
        if fut.result() == "provider_error":
            raise ProviderUnavailableError(f"episode ended with provider_error: {rec.failure}") from rec.failure

    async def _run_gaia2(self, instruction: str, path: Path, trial_dir: Path, context: AgentContext) -> None:
        """A Gaia2 session: the world prepared from the task dir, the interactive orchestrator acting in it, then
        the world's events and hard verdict written (also after a cancel, so the verifier has one)."""
        from ..gaia2.world import env_flags
        from .gaia2 import WORKDIR, make_world, session_hints, write_results
        i = self.config.interactive
        if i is None or i.world != "gaia2":
            raise HintError(f"{path.name} is a Gaia2 task: its condition needs interactive.world: gaia2")
        world = await asyncio.to_thread(make_world, self.config, path)
        hints = session_hints(world)
        rec = self.recorder = EpisodeRecorder(self.logs_dir, self.config, task_name=task_name(trial_dir),
                                              trial_name=trial_dir.name)
        rec.update(hint_order_seed=order_seed(i, sweep_round(trial_dir)), gaia2_env=env_flags())
        orch = InteractiveOrchestrator(self.config, world, rec, WORKDIR, hints, self.client_factory)
        fut = asyncio.ensure_future(asyncio.to_thread(orch.run, instruction))
        try:
            await asyncio.shield(fut)
        except asyncio.CancelledError:
            rec.stop_event.set()
            await asyncio.wait({fut}, timeout=self.CANCEL_GRACE_SEC)
            rec.finalize("cancelled", "cancelled by harbor (agent timeout)")
            await asyncio.to_thread(write_results, world, self.logs_dir)
            raise
        finally:
            self._fill_context(context)
        v = await asyncio.to_thread(write_results, world, self.logs_dir)
        rec.update(gaia2_success_hard=v.get("success"))
        if fut.result() == "billing_error":
            raise rec.failure
        if fut.result() == "provider_error":
            raise ProviderUnavailableError(f"episode ended with provider_error: {rec.failure}") from rec.failure

    def _hints(self, trial_dir: Path) -> list | None:
        """The interactive episode's hint schedule, or None for a batch episode."""
        if self.config.interactive is None:
            return None
        if self.config.interactive.task == "connectk":  # the instruction only
            return []
        path = task_path(trial_dir)
        if path is None:
            raise HintError(f"{trial_dir}/config.json names no task path: an interactive episode needs the task dir")
        return schedule(self.config.interactive, path, path.name, os.environ.get(HINTS_DIR_ENV), sweep_round(trial_dir))

    async def _connectk_start(self, environment: Any) -> dict[str, Any]:
        """``interactive.task: connectk``: write the deadline and start the CPU sampler in the sandbox. A failure
        fails the trial: the grader needs the deadline. First it copies the handout files over the image's."""
        files, remove = CONNECTK_HANDOUTS[self.config.interactive.connectk_handout]
        dirs = sorted({str(Path(t).parent) for _, t in files})
        await environment.exec(" ".join(["mkdir -p", *dirs] + (["&& rm -f", *remove] if remove else [])),
                               timeout_sec=30)
        for name, target in files:
            await environment.upload_file(CONNECTK_ROOT / name, target)
        await environment.exec("chmod +x /usr/local/bin/submit", timeout_sec=30)
        res = await environment.exec(connectk_start(self.config.interactive.wall_clock_sec), timeout_sec=60)
        m = re.search(r"__SB_CK (\d+) ([\d.]+)", res.stdout or "")
        if m is None:
            raise RuntimeError(f"connectk start failed: {((res.stdout or '') + (res.stderr or ''))[-500:]}")
        return {"cores": int(m.group(1)), "sandbox_t0": float(m.group(2)),
                "wall_clock_sec": self.config.interactive.wall_clock_sec, "grace_sec": DEADLINE_GRACE_SEC}

    async def _kill(self, environment: Any, state_root: str) -> dict[str, Any]:
        """SIGKILL the agent commands still running; returns the episode's ``cancel_kill``."""
        try:
            res = await asyncio.wait_for(environment.exec(kill_script(state_root), timeout_sec=self.KILL_TIMEOUT_SEC),
                                         self.KILL_TIMEOUT_SEC + 10)
        except Exception as e:  # recorded; the trial is graded either way
            return {"ok": False, "n_killed": None, "error": f"{type(e).__name__}: {e}"[:500]}
        m = re.search(r"__SB_KILLED (\d+)", res.stdout or "")
        if m is None:
            return {"ok": False, "n_killed": None, "error": f"unexpected output: {(res.stdout or '')[-300:]}"}
        return {"ok": True, "n_killed": int(m.group(1)), "error": None}

    def _fill_context(self, context: AgentContext) -> None:
        """Tokens and cost (from the config's prices) per model, and the episode in metadata."""
        rec = self.recorder
        if rec is None:
            return
        models = {m.model: m for m in (self.config.orchestrator, self.config.subagent_model)}
        usage: dict[str, ModelUsage] = {}
        for c in list(rec.records["calls"]):
            u = usage.setdefault(c["model"], ModelUsage(cost_usd=0.0))
            u.n_input_tokens += c["prompt_tokens"]
            u.n_cache_tokens += c["cached_tokens"]
            u.n_output_tokens += c["completion_tokens"]
            m = models[c["model"]]
            if None in (m.price_in, m.price_cache_read, m.price_out) or u.cost_usd is None:
                u.cost_usd = None
            else:
                u.cost_usd += ((c["prompt_tokens"] - c["cached_tokens"]) * m.price_in + c["cached_tokens"]
                               * m.price_cache_read + c["completion_tokens"] * m.price_out) / 1e6
        context.model_usage = usage
        context.n_input_tokens = sum(u.n_input_tokens for u in usage.values())
        context.n_cache_tokens = sum(u.n_cache_tokens for u in usage.values())
        context.n_output_tokens = sum(u.n_output_tokens for u in usage.values())
        costs = [u.cost_usd for u in usage.values()]
        context.cost_usd = None if None in costs else sum(costs)
        context.metadata = {k: v for k, v in rec.episode.items() if k != "config"}
