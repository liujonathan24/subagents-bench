"""Write the Connect 5 timed-training harbor task (docs/CONNECTK.md, *The task*).

    python -m subagents_bench.connectk.task tasks/connectk --image IMAGE     # IMAGE: from `prime images push`

Writes ``OUT/connectk-train/``:

- ``task.toml``: the prebuilt image (harbor's Prime environment needs one), 4 CPUs, 8 GB.
- ``instruction.md``: the task (``handout/instruction.md``).
- ``environment/``: the Dockerfile and its build context, for ``prime images push``. The image has Python, CPU torch,
  a C compiler, connect-k's ``connectk`` package (``/opt/connectk``, its engine built) with only the given bots of
  the panel and ``random`` and ``balanced`` in ``BOTS["connect5"]``, the starter (``/workspace``: ``train.py``,
  ``model.py``) and ``submit``.
- ``tests/``: the grader (``test.sh``, ``grade.py``) with what only it needs: connect-k's full code (``ck/``: every
  bot, and ``organizer`` for the strong bot) and the panel (``sb/subagents_bench/connectk``).

The session's deadline and CPU sampler come from the harness (harness/harbor_agent.py, ``interactive.task:
connectk``), not from the task.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from . import connectk_dir
from .panel import GIVEN

NAME = "connectk-train"
HERE = Path(__file__).resolve().parent
HANDOUT_BOTS = ("random", *GIVEN, "balanced")  # balanced: connectk's `check` plays it
CPUS, MEMORY_MB, STORAGE_MB = 4, 8192, 10240

TASK_TOML = """\
version = "1.0"

[metadata]
category = "machine-learning"
tags = ["connect5", "timed-training", "cpu"]

[agent]
# The session ends at the condition's interactive.wall_clock_sec; this is harbor's cap above every budget.
timeout_sec = {agent_timeout}

[verifier]
timeout_sec = 900.0

[environment]
docker_image = "{image}"
cpus = {cpus}
memory_mb = {memory_mb}
storage_mb = {storage_mb}
"""

DOCKERFILE = """\
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends build-essential procps \\
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy \\
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY connectk /opt/connectk/connectk
ENV PYTHONPATH=/opt/connectk
RUN python -m connectk build
COPY workspace /workspace
COPY submit /usr/local/bin/submit
RUN chmod +x /usr/local/bin/submit
WORKDIR /workspace
"""

# appended to the handout's connectk/core.py
HANDOUT_ROSTER = """

# subagents-bench (docs/CONNECTK.md): the Connect 5 bots of this handout. The judges are held out.
BOTS["connect5"] = {{n: s for n, s in BOTS["connect5"].items() if n in {names!r}}}
"""

IGNORE = shutil.ignore_patterns("_build", "__pycache__", "*.pyc", ".DS_Store")


def write_task(out: Path, image: str, agent_timeout: float = 7200.0) -> Path:
    ck = connectk_dir()
    if not (ck / "connectk" / "core.py").is_file():
        raise SystemExit(f"no connect-k checkout at {ck}: run scripts/get_connectk.sh")
    task = out / NAME
    if task.exists():
        shutil.rmtree(task)
    env, tests = task / "environment", task / "tests"
    env.mkdir(parents=True)
    (task / "task.toml").write_text(TASK_TOML.format(agent_timeout=agent_timeout, image=image, cpus=CPUS,
                                                     memory_mb=MEMORY_MB, storage_mb=STORAGE_MB))
    shutil.copy(HERE / "handout" / "instruction.md", task / "instruction.md")

    (env / "Dockerfile").write_text(DOCKERFILE)
    shutil.copytree(ck / "connectk", env / "connectk", ignore=IGNORE)
    core = env / "connectk" / "core.py"
    core.write_text(core.read_text() + HANDOUT_ROSTER.format(names=HANDOUT_BOTS))
    (env / "workspace").mkdir()
    for f in ("train.py", "model.py"):
        shutil.copy(HERE / "handout" / f, env / "workspace" / f)
    shutil.copy(HERE / "handout" / "submit", env / "submit")

    shutil.copytree(HERE / "grader", tests, ignore=IGNORE)
    shutil.copytree(ck / "connectk", tests / "ck" / "connectk", ignore=IGNORE)
    (tests / "ck" / "organizer").mkdir(parents=True)
    for f in ("__init__.py", "heldout.py", "strong.c"):
        shutil.copy(ck / "organizer" / f, tests / "ck" / "organizer" / f)
    sb = tests / "sb" / "subagents_bench"
    (sb / "connectk").mkdir(parents=True)
    shutil.copy(HERE.parent / "__init__.py", sb / "__init__.py")
    for f in ("__init__.py", "panel.py"):
        shutil.copy(HERE / f, sb / "connectk" / f)
    for f in (tests / "test.sh", env / "submit"):
        f.chmod(0o755)
    return task


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path, help="the dataset dir (a sweep's dataset_path)")
    ap.add_argument("--image", required=True, help="the task image, as `prime images push` names it")
    args = ap.parse_args()
    print(write_task(args.out, args.image))


if __name__ == "__main__":
    main()
