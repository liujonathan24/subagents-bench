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


def test_connectk_handouts_match_the_config_and_exist():
    import pytest
    from fakes import make_config
    from subagents_bench.config import CONNECTK_HANDOUTS, ConfigError
    from subagents_bench.harness.harbor_agent import CONNECTK_HANDOUTS as COPIES, CONNECTK_ROOT
    assert set(COPIES) == set(CONNECTK_HANDOUTS)
    for files, _ in COPIES.values():
        assert all((CONNECTK_ROOT / name).is_file() for name, _ in files)
        assert ("handout/submit", "/usr/local/bin/submit") in files
    with pytest.raises(ConfigError, match="connectk_handout"):
        make_config(interactive={"connectk_handout": "v3"})


def test_imitation_task_ships_the_fixed_network(tmp_path):
    from subagents_bench.connectk import connectk_dir
    from subagents_bench.connectk.task import NAME_IMITATION, write_task
    if not (connectk_dir() / "connectk" / "core.py").is_file():
        import pytest
        pytest.skip("no connect-k checkout")
    task = write_task(tmp_path, "img", imitation=True)
    assert task.name == NAME_IMITATION
    from subagents_bench.connectk.task import HERE
    assert (task / "tests" / "model.py").read_text() == (HERE / "handout_v2" / "model.py").read_text()
    assert "imitation" in (task / "instruction.md").read_text().splitlines()[0]
    assert not (write_task(tmp_path, "img") / "tests" / "model.py").exists()


def test_grader_work_stats_count_by_deadline_and_submission(tmp_path, monkeypatch):
    import importlib.util
    import json
    from pathlib import Path
    monkeypatch.setenv("SB_DIR", str(tmp_path))
    spec = importlib.util.spec_from_file_location(
        "_grade", Path(__file__).parents[1] / "subagents_bench" / "connectk" / "grader" / "grade.py")
    grade = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grade)
    rows = [{"t": 10, "src": "gen_data", "positions": 100, "games": 5},
            {"t": 20, "src": "clone", "run": "a", "steps": 50, "samples": 12800},
            {"t": 30, "src": "clone", "run": "a", "steps": 90, "samples": 23040},
            {"t": 35, "src": "gen_data", "positions": 40, "games": 2},
            {"t": 40, "src": "clone", "run": "b", "steps": 10, "samples": 2560},
            {"t": 99, "src": "gen_data", "positions": 1000, "games": 50}]  # after the deadline
    (tmp_path / "work.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "train.json").write_text(json.dumps({"steps": 90, "samples": 23040, "data_positions": 100}))
    w = grade.work_stats(deadline=50, t_last=32, graded=sub)
    assert (w["work_data_positions"], w["work_data_games"], w["work_train_steps"]) == (140, 7, 100)
    assert (w["work_at_submit_data_positions"], w["work_at_submit_train_steps"]) == (100, 90)
    assert (w["graded_steps"], w["graded_data_positions"]) == (90, 100)
    (tmp_path / "work.jsonl").unlink()
    assert grade.work_stats(50, 32, sub) == {}
