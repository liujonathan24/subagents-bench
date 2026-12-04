"""When a Gaia2 scenario's reference actions are due (``gaia2.due``: the shadow of ARE's judge and the hurry-up's rule),
against the reference runs (the oracle's own event log, as the agent's) of local Gaia2 tasks: the shadow's due times are
the judge's own (from its ``get_judge_kwargs`` after judging, nothing of ``gaia2.due``'s), also with every action 5 s
late (single-turn scenarios) and with an agent parent other than the anchor's done last; nothing is hurried when every
action is on time; a late action is hurried once, 5 s after it is due, and followed once done in its window; one done
outside its window is done_off and its children stay blocked; a write another action matches marks none done_off; the
count gate. Three scenarios by default (single-turn with ENV-anchored deletes and a message, two-turn with an
agent-anchored action, cross-turn placeholders); every one with ``SB_GAIA2_DUE_ALL=1`` (the 156 that pass the judge:
about 10 minutes)."""

from __future__ import annotations

import copy
import functools
import os
from pathlib import Path
from typing import Any, Callable

import pytest

REPO = Path(__file__).resolve().parents[1]
TASKS = REPO.parent / "gaia2-time" / "tasks"  # scripts/get_gaia2.sh's default
U27 = "universe_27_daamy9"  # 5 deletes due 2 s after their invite (33, 93, 123, 123, 185 s), the message at 240 s
U21 = "universe_21_lwmt8g"  # messages to one person due 40, 80 and 120 s after the start (their content not checked)
DEFAULT = (U27, "universe_22_eb0ae3", "universe_27_44qurs")

pytestmark = pytest.mark.skipif(not (TASKS / f"gaia2-time__{U27}").is_dir(), reason="no local Gaia2 tasks")


def scenarios() -> list[str]:
    if os.environ.get("SB_GAIA2_DUE_ALL") != "1" or not TASKS.is_dir():
        return list(DEFAULT)
    from subagents_bench.gaia2.tasks import ORACLE_FAILS
    names = sorted(p.name.split("__", 1)[1] for p in TASKS.glob("gaia2-time__*"))
    return [n for n in names if f"scenario_{n}" not in ORACLE_FAILS]


@functools.lru_cache(maxsize=None)
def scenario_json(name: str) -> str:
    pytest.importorskip("are.simulation")
    from subagents_bench.gaia2.tasks import load_scenario_json
    return load_scenario_json(TASKS / f"gaia2-time__{name}")


def prepared(name: str) -> tuple[Any, Any]:
    """(scenario, hard judge) as the session prepares them."""
    from subagents_bench.gaia2.tasks import use_local_filesystem
    from subagents_bench.gaia2.world import MAX_DURATION_SEC, hard_judge_config, load_scenario, prepare
    use_local_filesystem(TASKS / f"gaia2-time__{name}")
    sc = load_scenario(scenario_json(name))
    judge, _ = prepare(sc, hard_judge_config(), MAX_DURATION_SEC)
    return sc, judge


@functools.lru_cache(maxsize=None)
def shadow_judge(name: str) -> tuple[Any, Any]:
    """One prepared (scenario, judge) per scenario for the shadow, which only reads its judge."""
    return prepared(name)


def oracle_log(sc: Any, late: dict[str, float] | None = None, shift: float = 0.0,
               edit: Callable[[Any], Any] | None = None) -> list[Any]:
    """The reference run's events as the agent's log: every agent action ``shift`` s later, the ones named in
    ``late`` (oracle id prefix -> seconds) that much later, and ``edit`` applied to each agent action (None drops
    it)."""
    from are.simulation.types import EventType
    out = []
    for e in sc.oracle_run_event_log:
        if e.event_type == EventType.VALIDATION:
            continue
        e = copy.copy(e)
        if e.event_type == EventType.AGENT:
            e.event_time += shift + next((d for k, d in (late or {}).items() if e.event_id.startswith(k)), 0.0)
            if edit is not None:
                e = edit(e)
                if e is None:
                    continue
        out.append(e)
    return sorted(out, key=lambda e: e.event_time)


def exact_dues(name: str, log: list[Any]) -> tuple[bool, dict[str, float | None]]:
    """(the hard judge's success, each agent action's due as the judge alone computes it after judging ``log``: from
    its ``get_judge_kwargs`` at the action's turn, ``max_parent_agent_event_time + event_time -
    max_parent_oracle_event_time`` (validation/judge.py:270-323); None where a parent is unmatched or the turn was never
    judged: the judge never reached it). Nothing of ``gaia2.due``'s."""
    from are.simulation.environment import Environment
    from are.simulation.types import EventLog, EventType
    from subagents_bench.gaia2.world import verdict
    sc, judge = prepared(name)
    env = Environment()
    env.event_log = EventLog.from_list_view(log)
    ok = verdict(sc, judge, env, lambda w: w, "hard", None)["success"]
    st, out = judge.state, {}
    last = st.turn_idx  # the last turn judged
    for k, evs in enumerate(st.turn_to_oracle_events):
        st.turn_idx = k  # get_judge_kwargs reads the turn's graph and events
        for oe in evs:
            if oe.event_type != EventType.AGENT:
                continue
            out[oe.event_id] = None
            if k <= last and all(p in st.oracle_id_to_agent_idx for p in st.current_turn_oracle_graph[oe.event_id]):
                kw = judge.get_judge_kwargs(oe)
                rel = oe.event_time - kw["max_parent_oracle_event_time"]
                out[oe.event_id] = kw["max_parent_agent_event_time"] + rel
    st.turn_idx = last
    return ok, out


def replay(judge: Any, log: list[Any], step: float = 0.5, tail: float = 40.0) -> tuple[Any, list[tuple[str, float]]]:
    """The hurry-up stepped through the session's world time as if the agent waited throughout: (the rule, its
    hurries as (oracle id, seconds after the start))."""
    from subagents_bench.gaia2.due import HurryUp
    t0 = float(judge.state.scenario_start_time)
    now = [t0]
    hurry = HurryUp(judge, lambda: [e for e in log if e.event_time <= now[0]], lambda: now[0])
    fires = []
    while now[0] <= max(e.event_time for e in log) + tail:
        fires += [(h["oracle_id"], h["hurried_sec"]) for h in hurry.take()]
        now[0] += step
    return hurry, fires


def final(judge: Any, log: list[Any]) -> dict[str, Any]:
    """Every agent action's :class:`Due` at the end of its turn."""
    from subagents_bench.gaia2.due import DueShadow
    shadow = DueShadow(judge)
    out = {}
    for k in range(len(shadow.ref)):
        out.update(shadow.state(log, turn=k)[3])
    return out


def oracle_id(judge: Any, prefix: str) -> str:
    from subagents_bench.gaia2.due import reference
    return next(r.oracle_id for rows in reference(judge) for r in rows if r.oracle_id.startswith(prefix))


@pytest.mark.parametrize("name", scenarios())
def test_due_is_the_judges_on_the_reference_run(name):
    """On the reference run (and, single-turn, with every action 5 s late: agent-anchored windows move with it) the
    shadow's due time is the judge's own for every time-checked action, every action is matched by the end of its
    turn, nothing is hurried (each is done by its due time + 5 s), and the judge's oracle events are untouched."""
    sc, judge = shadow_judge(name)
    held = [(e, dict(getattr(e.action, "resolved_args", None) or {})) for evs in judge.state.turn_to_oracle_events
            for e in evs if e.action is not None]
    for shift in (0.0, 5.0) if sc.nb_turns == 1 else (0.0,):
        log = oracle_log(sc, shift=shift)
        ok, exact = exact_dues(name, log)
        assert ok, f"the reference run fails the judge (shift {shift})"
        got = final(judge, log)
        assert set(got) == set(exact)
        for oid, d in got.items():
            assert d.status == "matched", (oid, d)
            if d.checked:
                assert d.due == pytest.approx(exact[oid], abs=1e-6), (oid, d)
        _, fires = replay(judge, log)
        assert fires == []
    assert all(dict(getattr(e.action, "resolved_args", None) or {}) == r for e, r in held)


def test_a_late_action_is_hurried_once_and_followed():
    """The first delete done 10 s after it is due (in its window): hurried once, 5 s after its due time, and followed;
    nothing else is hurried."""
    sc, judge = shadow_judge(U27)
    first = oracle_id(judge, "OracleEvent-AGENT-b1")
    log = oracle_log(sc, late={first: 10.0})
    hurry, fires = replay(judge, log)
    assert fires == [(first, 38.0)]
    [h] = hurry.outcomes([{**r, "t_world_delivered": r["t_world"]} for r in hurry.fired.values()])  # sent at once
    assert (h["due_sec"], h["anchor"], h["rel_sec"], h["status"], h["agent_sec"], h["followed"]) == (
        33.0, "ENV", 2.0, "matched", 43.0, True)
    [h] = hurry.outcomes([dict(r) for r in hurry.fired.values()])  # never sent: never followed
    assert (h["status"], h["followed"]) == ("matched", False)
    assert exact_dues(U27, log)[0]


def test_an_action_done_off_window_is_never_matched_and_its_children_stay_blocked():
    """The first delete done 40 s after it is due (past its window): hurried at +5 s, then done_off, not followed;
    the message to the user, whose parents it is among, stays blocked (the judge never reaches it) and is never
    hurried, though it is done on time."""
    sc, judge = shadow_judge(U27)
    first, message = oracle_id(judge, "OracleEvent-AGENT-b1"), oracle_id(judge, "OracleEvent-AGENT-ac")
    log = oracle_log(sc, late={first: 40.0})
    hurry, fires = replay(judge, log)
    assert fires == [(first, 38.0)]
    [h] = hurry.outcomes(list(hurry.fired.values()))
    assert (h["status"], h["agent_sec"], h["followed"]) == ("done_off", 73.0, False)
    end = final(judge, log)
    assert end[message].status == "blocked" and end[message].due is None
    assert not exact_dues(U27, log)[0]


def test_count_gate():
    """The last delete (due 185 s) made with a wrong event id: the action is not done, but the agent has made as many
    deletes as the reference has, so it is not hurried; without that delete it is, at 190 s."""
    sc, judge = shadow_judge(U27)
    last = oracle_id(judge, "OracleEvent-AGENT-e2")

    def wrong_id(e: Any) -> Any:
        if e.event_id != last:
            return e
        e.action = copy.copy(e.action)
        e.action.args = {**e.action.args, "event_id": "not-an-event"}
        e.action.resolved_args = {**(e.action.resolved_args or {}), "event_id": "not-an-event"}
        return e

    log = oracle_log(sc, edit=wrong_id)
    assert final(judge, log)[last].status == "pending"
    assert replay(judge, log)[1] == []
    dropped = oracle_log(sc, edit=lambda e: None if e.event_id == last else e)
    assert replay(judge, dropped)[1] == [(last, 190.0)]


def test_a_failing_shadow_stops_the_hurry_up_not_the_session():
    from subagents_bench.gaia2.due import HurryUp
    _, judge = shadow_judge(U27)

    def gone() -> list:
        raise RuntimeError("the event log is gone")

    hurry = HurryUp(judge, gone, lambda: judge.state.scenario_start_time + 40.0)
    assert hurry.take() == [] and not hurry.pending() and hurry.next_at() is None
    assert hurry.error == "RuntimeError: the event log is gone"


def test_the_message_to_the_user_is_due_after_its_writes():
    """The message to the user (due 19 s after the last invite, at 240 s) never sent: hurried at 245 s; with a delete
    missing as well, it is never due (blocked) and only the delete is hurried."""
    sc, judge = shadow_judge(U27)
    message, first = oracle_id(judge, "OracleEvent-AGENT-ac"), oracle_id(judge, "OracleEvent-AGENT-b1")
    no_message = oracle_log(sc, edit=lambda e: None if e.event_id == message else e)
    assert replay(judge, no_message)[1] == [(message, 245.0)]
    neither = oracle_log(sc, edit=lambda e: None if e.event_id in (message, first) else e)
    assert replay(judge, neither)[1] == [(first, 38.0)]


@pytest.mark.parametrize("name, late, child, by", [
    ("universe_21_bdn1w8", "OracleEvent-AGENT-a77a2587", "OracleEvent-AGENT-a851cc4d", 4.0),  # its anchor: the checkout
    ("universe_23_6san8i", "OracleEvent-AGENT-7e258f3d", "OracleEvent-AGENT-866fde4d", 62.0),  # its anchor: a message
])
def test_due_counts_from_the_parent_latest_in_the_reference(name, late, child, by):
    """An action due 62 s in with two parents, one of them an agent action that is not its anchor (it is earlier in
    the reference) and not time-checked: done ``by`` s late, after the anchor, it is the latest parent live, and the
    action 3 s late. The due still counts from the anchor (62 s), as the judge's does, not from the latest parent live
    (65 s); the action is matched and not hurried."""
    sc, judge = shadow_judge(name)
    late, child = oracle_id(judge, late), oracle_id(judge, child)
    log = oracle_log(sc, late={late: by, child: 3.0})
    ok, exact = exact_dues(name, log)
    assert ok
    t0 = judge.state.scenario_start_time
    d = final(judge, log)[child]
    assert d.status == "matched" and d.due == pytest.approx(exact[child], abs=1e-6)
    assert exact[child] - t0 == pytest.approx(62.0)
    assert replay(judge, log)[1] == []


def test_a_write_another_action_matches_marks_none_done_off():
    """Messages to one person due 40, 80 and 120 s after the start (``U21``). The first never sent: pending, not
    done_off by the second's write, and hurried at 45 s. The first sent at 70 s (past its window) and the second never:
    the one write is the second's match (in its window), so the first is pending and the only one hurried (one write
    cannot tell which message is missing)."""
    sc, judge = shadow_judge(U21)
    first, second = oracle_id(judge, "OracleEvent-AGENT-135cea1e"), oracle_id(judge, "OracleEvent-AGENT-bd26f312")
    t0 = judge.state.scenario_start_time
    for log, second_sec in ((oracle_log(sc, edit=lambda e: None if e.event_id == first else e), 80.0),
                            (oracle_log(sc, late={first: 30.0}, edit=lambda e: None if e.event_id == second else e),
                             70.0)):
        end = final(judge, log)
        assert (end[first].status, end[first].agent_t) == ("pending", None)
        assert end[second].status == "matched" and end[second].agent_t - t0 == pytest.approx(second_sec)
        hurry, fires = replay(judge, log)
        assert fires == [(first, 45.0)]
        [h] = hurry.outcomes(list(hurry.fired.values()))
        assert (h["status"], h["agent_sec"], h["followed"]) == ("pending", None, False)
