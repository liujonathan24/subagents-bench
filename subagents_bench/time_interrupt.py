"""The time interrupt (docs/DESIGN.md, *Time interrupt*; ``interactive.time_interrupt_every_sec``): every X seconds of
session time the harness sends the time since the session started, "[3:12 elapsed]", as a user message. A tick that
comes while the model reasons stops its call at a line end of the reasoning (:class:`TimeStop`), the reasoning so far
kept; a tick during a wait ends the wait; any other tick (a tool running, the reply's text or tool call streaming)
waits for the next delivery. Ticks that pile up go as one message, the time when it is sent.

:class:`Ticks` is the session's tick count: which tick is due, and when the next one comes.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Callable

from .cot_clock import LINE_WAIT_SEC


class Ticks:
    """The session's ticks, one every ``every_sec`` from ``t0`` (the first at ``t0 + every_sec``). ``due(now)``: a tick
    has come that no message has sent yet; ``take(now)`` marks every tick up to ``now`` sent and returns how many
    there were (0 when none was due)."""

    def __init__(self, t0: float, every_sec: float):
        self.t0, self.every_sec = t0, every_sec
        self.sent = 0  # ticks sent so far (1 is the first, at t0 + every_sec)
        self._lock = threading.Lock()

    def _upto(self, now: float) -> int:
        return max(0, math.floor((now - self.t0) / self.every_sec + 1e-9))

    def due(self, now: float) -> bool:
        with self._lock:
            return self._upto(now) > self.sent

    def next_at(self) -> float:
        """When the next tick not sent comes (now or in the past when one is due)."""
        with self._lock:
            return self.t0 + (self.sent + 1) * self.every_sec

    def take(self, now: float) -> int:
        with self._lock:
            n = self._upto(now) - self.sent
            if n <= 0:
                return 0
            self.sent += n
            return n


class TimeStop:
    """The time interrupt's rule for one orchestrator call (``CallCancel.stop_rule``), checked after every chunk that
    carried data (``CallCancel.check_stop``). The stop comes due with the first chunk at which a tick is due
    (``due(now)``) while the reply is still reasoning (reasoning streamed, no text and no tool call yet), and is made
    at the first newline of the reasoning at or after where that chunk starts (the cut just after it: the rest of the
    chunk is dropped), or, without one, ``line_wait_sec`` after the due chunk at the first chunk then (mid-line,
    everything kept). Once the reply's text or a tool call has started it never stops the call, and a reply with no
    reasoning is never stopped. A retried attempt starts over.

    After a stop: ``t_due``, ``t_stop``, ``kept`` (the reasoning up to the cut), ``dropped`` (its characters streamed
    past the cut) and ``mid_line``."""

    def __init__(self, due: Callable[[float], bool], line_wait_sec: float = LINE_WAIT_SEC):
        self.due, self.line_wait_sec = due, line_wait_sec
        self._acc: Any = None  # the attempt the state below belongs to
        self.t_due: float | None = None
        self._due_at = 0  # the reasoning's length before the due chunk: the cut is the first newline from here
        self._seen = 0  # the reasoning's length at the last check: where the next chunk's reasoning starts
        self.closed = False  # the reply's text or a tool call has started
        self.t_stop: float | None = None
        self.kept = ""
        self.dropped = 0
        self.mid_line = False

    def __call__(self, cancel: Any, now: float) -> bool:
        acc = cancel.acc
        if acc is None:
            return False
        if acc is not self._acc:  # a new attempt (a retry): start over
            self._acc, self.t_due, self._due_at, self._seen, self.closed = acc, None, 0, 0, False
        reasoning = "".join(list(acc.reasoning))
        before, self._seen = self._seen, len(reasoning)
        if self.closed or acc.text or cancel.in_tool_call:  # the decision is made: let it act
            self.closed = True
            return False
        if not reasoning:
            return False
        if self.t_due is None:
            if not self.due(now):
                return False
            self.t_due, self._due_at = now, before
        nl = reasoning.find("\n", self._due_at)
        if nl >= 0:
            cut = nl + 1
        elif now - self.t_due >= self.line_wait_sec:
            cut = len(reasoning)
        else:
            return False
        self.t_stop, self.kept, self.dropped, self.mid_line = now, reasoning[:cut], len(reasoning) - cut, nl < 0
        return True
