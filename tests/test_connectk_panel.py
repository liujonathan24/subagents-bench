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


def test_gap_curves_and_effective_budget():
    from subagents_bench.connectk.gap import effective_budget, mean_curve, score_at
    runs = [[(60, 0.1), (120, 0.3), (180, 0.4)], [(60, 0.2), (120, 0.3), (180, 0.6)]]
    assert score_at(runs, 130) == 0.3 and abs(score_at(runs, 30) - 0.15) < 1e-9 and abs(score_at(runs, 999) - 0.5) < 1e-9
    curve = mean_curve(runs)
    assert [t for t, _ in curve] == [60, 120, 180]
    assert abs(effective_budget(curve, 0.4) - 150) < 1e-9  # halfway from 0.3 (120 s) to 0.5 (180 s)
    assert effective_budget(curve, 0.9) is None


def test_starter_settings_are_untuned_literals():
    from subagents_bench.connectk.bench import starter
    cfg, net = starter()
    assert net == {"hidden": 192, "layers": 3} and set(cfg["opponents"]) == {"threats", "turtle", "stacker", "rusher",
                                                                            "sloppy"}
