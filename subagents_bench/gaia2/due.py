"""When a Gaia2 scenario's reference actions are due, as the session goes, and the hurry-up (docs/DESIGN.md,
*Hurry-up*; ``interactive.hurry_when_due``): while the agent waits, an action of the reference that is due and not
done yet gets one "Hurry up: do now whatever is due." A diagnostic: it uses the reference's timing on purpose.

How ARE 1.2.0's judge (``GraphPerEventJudge``; paths relative to ``are/simulation``) times an action of the agent: the
reference actions of turn k are the oracle run's events of that turn that its filter keeps (ENV and USER events, the
agent's non-failed WRITE actions), in its topological order, each with its parents in the turn's graph
(``judge.state.turn_to_oracle_events``, ``turn_to_oracle_graph``). An action's reference delay is ``rel = oracle time
- max(its parents' oracle times, the scenario start)``; it is time-checked iff ``rel > 1`` s (or it has an absolute
time or a comparator: none in the time split). Its anchor is the latest live time among the parents whose oracle time
is that max (ties kept; none: the start), each the live event the judge matched it to: an ENV or USER parent the live
event with its id, an agent parent the agent's action matched to it (``validation/judge.py:270-323``). So ``due =
anchor + rel``, and the agent's action passes in ``[due - 10, due + 25]`` (``validation/event_judge.py:132-169``).

:class:`DueShadow` is ARE's matching run again over the live log so far (the shadow): per turn up to the agent's
current one (turns end at the agent's messages to the user), the ENV and USER events by id, then each reference
action in ARE's order: **blocked** while a parent is unmatched (not happened, or not done in its window), else its
due is known; **matched** to the first agent write of the turn (or earlier) not matched yet, after all its parents
(causality), that ARE's own per-event judge accepts (the time check and the hard argument checks, placeholders
resolved over the shadow's matches; no LLM); else, once every action of the turn has been matched or not, in that
order, **done_off** if such a write, neither matched nor done_off, passes the argument checks alone (done outside its
window: the judge fails it, and doing it again would only fail the count check); else **pending**. A write done
off-window is never entered in the matches (the judge never matches it): the action's children stay blocked, as the
judge never reaches them; one such write marks at most one action done_off, and a write an action matches marks
none. Earlier turns' matches are kept (a later turn's placeholders may point at them). The oracle events the judge
holds are never changed: placeholders are resolved into private copies. Validated against the judge's own windows on
the reference runs of the 156 scenarios (681 time-checked actions; the 462 of the 94 single-turn ones also with every
action 5 s late; tests/test_gaia2_due.py).

:class:`HurryUp` is the rule on top, in world time: an action is hurried once, while the agent waits, if it is
time-checked, pending, ``due + grace <= now < due + until`` (5 s and 20 s: the window closes at ``due + 25``), and the
count gate is open (the agent has made fewer writes of its tool in the current turn than the reference has).
"""

from __future__ import annotations

import contextlib
import copy
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

HURRY_GRACE_SEC = 5.0  # an action is hurried from this long after it is due (not just as the agent acts on its own)
HURRY_UNTIL_SEC = 20.0  # ... until this long after (its window closes at +25 s: time left to do it)
START = None  # an argmax parent: the scenario start


@dataclass
class Ref:
    """One event of the reference (an oracle event the judge holds) in its turn."""

    oracle_id: str
    kind: str  # ENV, USER or AGENT
    tool: str
    turn: int
    parents: list[str]
    argmax: list[str | None]  # the parents (START: the scenario start) whose oracle time is the max: the anchor's
    rel: float  # the reference delay after the anchor
    absolute: float | None
    checked: bool  # time-checked
    event: Any = field(repr=False, default=None)  # a private copy (placeholders are resolved into it)
    resolved: dict = field(repr=False, default_factory=dict)  # its resolved args as the judge holds them


@dataclass
class Due:
    """A reference action of the agent as the shadow sees it now (module doc)."""

    oracle_id: str
    tool: str
    turn: int
    status: str  # blocked, pending, matched or done_off
    checked: bool
    rel: float
    due: float | None = None
    anchor: str | None = None  # what the anchor is: ENV, USER, AGENT, start or absolute
    agent_t: float | None = None  # the matching write's time (matched, done_off)


def _private_copy(e: Any) -> tuple[Any, dict]:
    c = copy.copy(e)
    resolved: dict = {}
    if e.action is not None:
        c.action = copy.copy(e.action)
        resolved = dict(getattr(e.action, "resolved_args", None) or {})
        c.action.resolved_args = dict(resolved)
    return c, resolved


def reference(judge: Any) -> list[list[Ref]]:
    """Per turn, the reference's events in the judge's order, with what times each agent action."""
    from are.simulation.types import EventType
    st = judge.state
    if not st.initialized:
        raise ValueError("the judge is not initialized (gaia2.world.prepare does it)")
    threshold = float(judge.config.check_time_threshold_seconds)
    t0 = float(st.scenario_start_time)
    turns = []
    for ti, evs in enumerate(st.turn_to_oracle_events):
        graph = st.turn_to_oracle_graph[ti]
        times = {e.event_id: e.event_time for e in evs}
        rows = []
        for e in evs:
            parents = list(graph.get(e.event_id, []))
            pt = [times[p] for p in parents] + [t0]
            mx = max(pt)
            argmax = [(parents + [START])[i] for i, t in enumerate(pt) if t >= mx]
            rel = float(e.event_time - mx)
            agent = e.event_type == EventType.AGENT
            checked = agent and (e.absolute_event_time is not None or rel > threshold
                                 or e.event_time_comparator is not None)
            ev, resolved = _private_copy(e) if agent else (e, {})
            rows.append(Ref(e.event_id, e.event_type.name, e.tool_name, ti, parents, argmax, rel,
                            e.absolute_event_time, checked, ev, resolved))
        turns.append(rows)
    return turns


def _env_like(e: Any) -> bool:
    """ENV or USER as ARE's filter makes it (an agent's add_email is ENV: validation/utils/event_utils.py:52-58)."""
    from are.simulation.types import EventType
    if e.event_type in (EventType.ENV, EventType.USER):
        return True
    a = e.action
    return (e.event_type == EventType.AGENT and a is not None and getattr(a, "function_name", None) == "add_email"
            and getattr(a, "class_name", None) in ("EmailClientApp", "EmailClientV2"))


def _kept(e: Any) -> Any:
    """``e`` as ARE's ``EnvAgentEventFilter`` keeps it for the judge (event_utils.py:44-113), or None, without
    changing the live event: a non-failed ENV or USER event that is not an expansion's, or a non-failed WRITE of the
    agent (a cab quotation is a READ); a ``makedirs`` is a copy named ``mkdir``."""
    from are.simulation.scenarios.utils.scenario_expander import ENV_EVENT_EXPANSION_TAG
    from are.simulation.types import EventType, OperationType
    if _env_like(e):
        return e if not e.failed() and ENV_EVENT_EXPANSION_TAG not in e.event_id else None
    a = e.action
    if e.event_type != EventType.AGENT or a is None or e.failed():
        return None
    if getattr(a, "function_name", None) == "get_quotation" and getattr(a, "class_name", None) == "CabApp":
        return None
    if getattr(a, "operation_type", None) != OperationType.WRITE:
        return None
    if getattr(a, "function_name", None) == "makedirs" and getattr(a, "class_name", None) == "SandboxLocalFileSystem":
        e = copy.copy(e)
        e._tool_name = "SandboxLocalFileSystem__mkdir"
    return e


def agent_turns(log: Iterable[Any]) -> tuple[list[Any], list[int], int]:
    """(the events the judge reads, in time order; each one's agent turn; the agent's current turn): turns end at the
    agent's messages to the user (validation/utils/scenario_utils.py:106-130)."""
    from are.simulation.scenarios.utils.turn_conditions import is_send_message_to_user
    evs = sorted((k for k in (_kept(e) for e in log) if k is not None), key=lambda e: e.event_time)
    turn, turns = 0, []
    for e in evs:
        turns.append(turn)
        if is_send_message_to_user(e):
            turn += 1
    return evs, turns, turn


class _JudgeView:
    """What ``get_judge_kwargs`` (validation/judge.py:270-323) reads of a judge, over the shadow's matching."""

    def __init__(self, st: Any, turn: int, evs: list[Any], o2a: dict[str, int]):
        self.state = self
        self.scenario_tasks = st.scenario_tasks
        self.oracle_event_id_to_turn_idx = st.oracle_event_id_to_turn_idx
        self.user_details = st.user_details
        self.current_turn_oracle_graph = st.turn_to_oracle_graph[turn]
        self.current_turn_oracle_events = st.turn_to_oracle_events[turn]
        self.scenario_start_time = st.scenario_start_time
        self.agent_events = evs
        self.oracle_id_to_agent_idx = o2a


class DueShadow:
    """ARE's matching over the live log so far (module doc). ``judge``: a hard judge prepared for the scenario
    (``Gaia2World.judge``), only read."""

    def __init__(self, judge: Any):
        from are.simulation.types import EventType
        self.judge = judge
        self.ref = reference(judge)
        self.t0 = float(judge.state.scenario_start_time)
        self.agent_judge = judge.event_judges[EventType.AGENT]
        self.n_ref = [Counter(r.tool for r in rows if r.kind == "AGENT") for rows in self.ref]

    def state(self, log: Iterable[Any], turn: int | None = None) -> tuple[int, list[Any], list[int], dict[str, Due]]:
        """(the agent's current turn (or ``turn``), the judged events, their turns, {oracle id: :class:`Due`} for that
        turn's actions; none once every turn is over)."""
        evs, turns, cur = agent_turns(log)
        if turn is not None:
            cur = turn
        if cur >= len(self.ref):
            return cur, evs, turns, {}
        o2a: dict[str, int] = {}
        a2o: dict[int, str] = {}
        off: set[int] = set()  # writes that marked an action done_off (never matched)
        out: dict[str, Due] = {}
        for k in range(cur + 1):  # earlier turns first: their matches persist and placeholders may point at them
            out = self._turn(k, evs, turns, o2a, a2o, off)
        return cur, evs, turns, out

    def _turn(self, k: int, evs: list[Any], turns: list[int], o2a: dict[str, int], a2o: dict[int, str],
              off: set[int]) -> dict[str, Due]:
        from are.simulation.validation.utils.event_utils import resolve_arg_placeholders
        rows = self.ref[k]
        kinds = {r.oracle_id: r.kind for r in rows}
        for r in rows:  # ENV and USER events: by id, in the agent's turn k (validation/judge.py:423-452)
            if r.kind in ("ENV", "USER"):
                for i, e in enumerate(evs):
                    if turns[i] == k and i not in a2o and e.event_id == r.oracle_id:
                        o2a[r.oracle_id], a2o[i] = i, r.oracle_id
                        break
        out: dict[str, Due] = {}
        left: list[tuple[Ref, Due, Any, dict]] = []  # the actions no write matches: (row, Due, its event, its kwargs)
        for r in rows:  # the judge's order (validation/utils/scenario_utils.py:238-241)
            if r.kind != "AGENT":
                continue
            d = Due(r.oracle_id, r.tool, k, "blocked", r.checked, r.rel)
            out[r.oracle_id] = d
            if not all(p in o2a for p in r.parents):
                continue
            if r.absolute is not None:
                d.due, d.anchor = float(r.absolute), "absolute"
            else:
                t, who = max((self.t0, "start") if p is START else
                             (float(evs[o2a[p]].event_time), kinds.get(p, "AGENT")) for p in r.argmax)
                d.due, d.anchor = t + r.rel, who
            oe = r.event
            if oe.action is not None:
                oe.action.resolved_args = dict(r.resolved)
            try:
                oe = resolve_arg_placeholders(event=oe, target_events=evs, event_id_to_target_event_idx=o2a)
                kw = dict(type(self.judge).get_judge_kwargs(_JudgeView(self.judge.state, k, evs, o2a), oe))
            except Exception:  # noqa: BLE001 - as the judge would fail on it: not due
                d.status, d.due, d.anchor = "blocked", None, None
                continue
            d.status = "pending"
            i = self._first(r, oe, kw, k, evs, turns, o2a, a2o, off, exact=True)
            if i is None:
                left.append((r, d, oe, kw))
                continue
            o2a[r.oracle_id], a2o[i] = i, r.oracle_id
            d.status, d.agent_t = "matched", float(evs[i].event_time)
        for r, d, oe, kw in left:  # done_off once the turn's matching is complete: never a write an action matches
            i = self._first(r, oe, kw, k, evs, turns, o2a, a2o, off, exact=False)
            if i is not None:
                off.add(i)
                d.status, d.agent_t = "done_off", float(evs[i].event_time)
        return out

    def _first(self, r: Ref, oe: Any, kw: dict, k: int, evs: list[Any], turns: list[int], o2a: dict[str, int],
               a2o: dict[int, str], off: set[int], exact: bool) -> int | None:
        """The first write of turn ``k`` or earlier of ``r``'s tool, neither matched nor done_off, after all its
        parents (causality: validation/judge.py:501-520), that :meth:`_accepts`; None if none."""
        for i, e in enumerate(evs):
            if i in a2o or i in off or turns[i] > k or e.tool_name != r.tool:
                continue
            if any(o2a[p] >= i for p in r.parents):
                continue
            if self._accepts(e, oe, kw, exact):
                return i
        return None

    def _accepts(self, e: Any, oe: Any, kw: dict, exact: bool) -> bool:
        """ARE's per-event judge (the time check and the hard argument checks), or its tool judge alone."""
        try:
            if exact:
                return bool(self.agent_judge(e, oe, **kw))
            return bool(self.agent_judge.tool_judges[oe.tool_name](e, oe, **kw))
        except Exception:  # noqa: BLE001 - a check that raises does not match
            return False


class HurryUp:
    """The hurry-up's rule over a live world (module doc). ``log()`` returns the world's completed events and
    ``clock()`` its time (world seconds); ``lock`` is held while the log is read. The session asks :meth:`take` while
    the agent waits, waits at most until :meth:`next_at`, and keeps an untimed wait from ending idle while
    :meth:`pending`; :meth:`outcomes` says, after the session, which hurried actions the agent then did in their
    window."""

    def __init__(self, judge: Any, log: Callable[[], list[Any]], clock: Callable[[], float], lock: Any = None,
                 grace: float = HURRY_GRACE_SEC, until: float = HURRY_UNTIL_SEC):
        self.shadow = DueShadow(judge)
        self.log, self.clock, self.lock = log, clock, lock
        self.grace, self.until = grace, until
        self.start = self.shadow.t0
        self.fired: dict[str, dict[str, Any]] = {}  # oracle id -> its hurry record
        self.error: str | None = None  # the shadow raised: no more hurries (episode.json hurry_error)
        self._key: Any = None
        self._cands: list[Due] = []

    def now(self) -> float:
        return float(self.clock())

    def _read(self) -> list[Any]:
        with self.lock if self.lock is not None else contextlib.nullcontext():
            return list(self.log())

    def candidates(self) -> list[Due]:
        """The current turn's time-checked actions that are pending, not hurried yet, and whose tool the agent has
        made fewer writes of in this turn than the reference has (the count gate); recomputed when the log grows. If
        the shadow raises, none from then on (``error``): the session goes on without the hurry-up."""
        if self.error is not None:
            return []
        try:
            log = self._read()
            if len(log) != self._key:
                cur, evs, turns, st = self.shadow.state(log)
                made = Counter(x.tool_name for i, x in enumerate(evs) if turns[i] == cur and not _env_like(x))
                ref = self.shadow.n_ref[cur] if cur < len(self.shadow.n_ref) else Counter()
                self._cands = [d for d in st.values() if d.checked and d.status == "pending" and d.due is not None
                               and made[d.tool] < ref[d.tool]]
                self._key = len(log)
        except Exception as e:  # noqa: BLE001 - a diagnostic: never the session's end
            self.error = f"{type(e).__name__}: {e}"[:500]
            return []
        return [d for d in self._cands if d.oracle_id not in self.fired]

    def take(self) -> list[dict[str, Any]]:
        """The actions to hurry now (``due + grace <= now < due + until``), each marked hurried and returned as its
        record (``hurry_ups`` in episode.json: docs/DATA.md)."""
        now = self.now()
        out = []
        for d in self.candidates():
            if d.due + self.grace <= now < d.due + self.until:
                rec = {"oracle_id": d.oracle_id, "tool": d.tool, "turn": d.turn, "rel_sec": round(d.rel, 3),
                       "anchor": d.anchor, "due_sec": round(d.due - self.start, 3),
                       "hurried_sec": round(now - self.start, 3), "t_world": now}
                self.fired[d.oracle_id] = rec
                out.append(rec)
        return out

    def next_at(self) -> float | None:
        """The world time of the next hurry on what is known now (None: none)."""
        now = self.now()
        ts = [d.due + self.grace for d in self.candidates() if d.due + self.grace > now]
        return min(ts) if ts else None

    def pending(self, before: float | None = None) -> bool:
        """Some action may still be hurried (its hurry has not come, or comes now; ``before``, a world time: one
        whose hurry comes before then, as a response timer counts only if it fires before the session's deadline)."""
        now = self.now()
        return any(now < d.due + self.until and (before is None or d.due + self.grace < before)
                   for d in self.candidates())

    def outcomes(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """``records`` (hurried actions) with, after the session, whether the agent then did each in its window
        (``followed``: the shadow matched it to a write at or after the hurry-up's delivery, ``t_world_delivered``,
        world time; never for one not delivered, which the agent never read), the write's time (``agent_sec``) and the
        action's final status (``status``)."""
        log = self._read()
        by_turn: dict[int, dict[str, Due]] = {}
        for rec in records:
            k = rec["turn"]
            if k not in by_turn:
                by_turn[k] = self.shadow.state(log, turn=k)[3]
            d = by_turn[k].get(rec["oracle_id"])
            t = d.agent_t if d is not None else None
            rec["status"] = d.status if d is not None else None
            rec["agent_sec"] = None if t is None else round(t - self.start, 3)
            sent = rec.get("t_world_delivered")
            rec["followed"] = bool(d is not None and d.status == "matched" and t is not None and sent is not None
                                   and t >= sent - 1e-6)
        return records
