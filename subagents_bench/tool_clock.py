"""The tool clock (docs/DESIGN.md, *Tool clock*; ``interactive.tool_clock``): the event clock's lines for each of the
orchestrator's tool calls, "<stamp> <tool> started" and "<stamp> <tool> ended" in the session clock ("[3:12
elapsed]"), written by the harness at the start and the end of the call's result on the chat endpoint, instead of
into the reasoning. The tools themselves are unchanged.

:func:`leak_fields` counts the model writing stamps or event lines itself, in its reasoning, its visible text and its
tool calls' arguments (where a stamp reaches the apps, and a Gaia2 judge).
"""

from __future__ import annotations

from typing import Any, Callable

from .cot_clock import EVENT_LABEL, EVENT_LINE_LIKE, STAMP_LIKE


def event_lines(events: list[tuple[float, str]], stamp: Callable[[float], str]) -> list[str]:
    """The event clock's lines, "<stamp> <label>", for (time, label) events; a label is fixed lowercase text
    (``cot_clock.EVENT_LABEL``), never the model's or the user's (ValueError)."""
    lines = []
    for t, label in events:
        if not EVENT_LABEL.fullmatch(label):
            raise ValueError(f"event label {label!r} is not fixed lowercase text")
        lines.append(f"{stamp(t)} {label}")
    return lines


def arg_strings(x: Any) -> list[str]:
    """Every string in a tool call's arguments, nested ones too."""
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict):
        return [s for v in x.values() for s in arg_strings(v)]
    if isinstance(x, (list, tuple)):
        return [s for v in x for s in arg_strings(v)]
    return []


def _stamps(text: str) -> int:
    return len(STAMP_LIKE.findall(text or ""))


def _event_lines(text: str) -> int:
    return sum(1 for line in (text or "").split("\n") if EVENT_LINE_LIKE.fullmatch(line.strip()))


def leak_fields(reasoning: str, text: str, arguments: list[Any]) -> dict[str, int]:
    """Stamps (``[3:12 elapsed]``, ``[05:35:54 UTC]``) and event lines (``calendar__get_events ended``, with a time or
    without) the model wrote itself: in its reasoning (``n_model_*``: the tool clock writes nothing there, so every one
    is the model's), its visible text (``n_text_*``) and its tool calls' arguments (``n_arg_*``: every string, nested ones
    too; a stamp in an email or a ``reply`` reaches the apps)."""
    strings = arg_strings(list(arguments))
    return {"n_model_stamps": _stamps(reasoning), "n_model_event_lines": _event_lines(reasoning),
            "n_text_stamps": _stamps(text), "n_text_event_lines": _event_lines(text),
            "n_arg_stamps": sum(map(_stamps, strings)), "n_arg_event_lines": sum(map(_event_lines, strings))}
