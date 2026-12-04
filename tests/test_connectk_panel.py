"""The Connect 5 judge panel (subagents_bench.connectk.panel): no Connect-k checkout needed."""

from subagents_bench.connectk.panel import ELO, GIVEN, HELDOUT, cut


def test_given_and_heldout_alternate_by_elo():
    ranked = sorted(ELO, key=ELO.get)
    assert set(ranked) == set(GIVEN) | set(HELDOUT) and not set(GIVEN) & set(HELDOUT)
    assert ranked[0::2] == list(GIVEN) and ranked[1::2] == list(HELDOUT)


def test_cut_to_lines_of_five():
    s = {"attack": [0, 1, 3, 9, 27, 81, 81], "defense": [0, 1.2, 4.8, 19.2, 76.8, 307.2, 0], "depth": 60}
    c = cut(s)
    assert c == {"attack": [0, 1, 3, 9, 27, 81], "defense": [0, 1.2, 4.8, 19.2, 76.8, 0], "depth": 60}
    assert s["attack"][-1] == 81 and len(s["defense"]) == 7  # the input is not changed
    assert cut({"depth": 4}) == {"depth": 4}
