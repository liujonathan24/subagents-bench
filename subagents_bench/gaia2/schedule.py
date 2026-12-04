"""The messages of a Gaia2 session (docs/DESIGN.md, *Gaia2*), in the shape of a SWE-sweep session's
(:class:`subagents_bench.hints.Hint`), so the records and the analysis are the same. The session sends only the
scenario's own messages: its task is message #1, at the start, a ``bug`` whose subtask is the scenario
(``subtask_id`` its scenario id, no files or tests); its other events (emails, messages, invites, ...) come from the
scenario itself, as the apps' notifications.
"""

from __future__ import annotations

from ..hints import Hint, Subtask


def schedule(scenario_id: str, task: str) -> list[Hint]:
    """The session's one message: #1, the scenario's task, at the start."""
    s = Subtask(scenario_id, (), ())
    return [Hint(0, 0.0, s, task, items=(s,), positions=(0,), msg_id=1)]
