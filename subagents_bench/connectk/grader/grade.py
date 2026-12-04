"""Grade a Connect 5 timed-training session (docs/CONNECTK.md, *Grading*).

Takes the last submission (``/var/lib/sb/submissions/<k>``, written by ``submit``) made by the deadline, scores it
against the panel (subagents_bench.connectk.panel: greedy games, 25 openings with both colors), and writes
``/logs/verifier/reward.json`` (numbers only; ``reward`` is the held-out score, 0 with no submission) and
``details.json``. From the CPU sampler's ``/proc/stat`` lines it adds the share of the CPU busy during the session
and the share of that work done after the last submission (lost work).
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import shutil
import signal
import sys

SB = pathlib.Path(os.environ.get("SB_DIR", "/var/lib/sb"))  # overrides for tests
OUT = pathlib.Path(os.environ.get("VERIFIER_DIR", "/logs/verifier"))
MAX_PARAMS = 250_000
OPENINGS = 25
GRADE_LIMIT_SEC = 120  # a network that keeps submit's limit grades in about 25 s; a search inside it takes minutes


class TooSlow(Exception):
    pass


def _alarm(signum, frame):
    raise TooSlow(f"grading took over {GRADE_LIMIT_SEC} s (a network grades in about 25 s)")


def read_float(path: pathlib.Path) -> float | None:
    try:
        return float(path.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def submissions() -> list[dict]:
    out = []
    root = SB / "submissions"
    for d in sorted(root.iterdir(), key=lambda p: int(p.name)) if root.is_dir() else []:
        if not d.name.isdigit():
            continue
        try:
            meta = json.loads((d / "meta.json").read_text())
            out.append({"k": int(d.name), "dir": d, "t_submit": float(meta["t_submit"]), "n_params": meta["n_params"]})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def load(folder: pathlib.Path):
    import torch
    # a task with a fixed network ships its model.py next to this file: only the weights and make_net's
    # arguments of the submission are used
    fixed = pathlib.Path(__file__).with_name("model.py")
    spec = importlib.util.spec_from_file_location(f"_graded_{folder.name}", fixed if fixed.is_file() else
                                                  folder / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.make_net(**json.loads((folder / "config.json").read_text()).get("net", {}))
    net.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
    n = sum(p.numel() for p in net.parameters())
    if n > MAX_PARAMS:
        raise ValueError(f"{n:,} parameters (limit {MAX_PARAMS:,})")
    return net.eval()


def cpu_samples(path: pathlib.Path) -> list[tuple[float, int, int]]:
    """(time, busy jiffies, all jiffies) per sampler line ("<epoch> cpu user nice system idle iowait ...")."""
    rows = []
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return rows
    for line in lines:
        f = line.split()
        if len(f) < 6 or f[1] != "cpu":
            continue
        try:
            t, v = float(f[0]), [int(x) for x in f[2:]]
        except ValueError:
            continue
        idle = v[3] + (v[4] if len(v) > 4 else 0)
        rows.append((t, sum(v[:8]) - idle, sum(v[:8])))
    return rows


def cpu_stats(t0: float | None, deadline: float | None, t_last: float | None) -> dict:
    """Busy share of all cores over the session, and the share of the busy work after the last submission."""
    rows = [r for r in cpu_samples(SB / "cpu.log") if t0 is None or deadline is None or t0 <= r[0] <= deadline]
    if len(rows) < 2:
        return {}
    busy, total = rows[-1][1] - rows[0][1], rows[-1][2] - rows[0][2]
    out = {"cpu_busy_share": busy / total if total else 0.0, "cpu_samples": len(rows)}
    if t_last is not None and busy:
        after = [r for r in rows if r[0] >= t_last]
        out["lost_work_share"] = (rows[-1][1] - after[0][1]) / busy if after else 0.0
    elif busy:
        out["lost_work_share"] = 1.0
    return out


def work_stats(deadline: float | None, t_last: float | None, graded: pathlib.Path | None) -> dict:
    """The imitation task's work record (SB/work.jsonl, written by gen_data.py and clone.py): positions and games
    generated and training steps by the deadline and by the last submission, and the training behind the graded
    network (its train.json). Empty for a task without the record."""
    rows = []
    for line in (SB / "work.jsonl").read_text().splitlines() if (SB / "work.jsonl").is_file() else []:
        try:
            r = json.loads(line)
            if deadline is None or float(r["t"]) <= deadline:
                rows.append(r)
        except (ValueError, KeyError, TypeError):
            continue
    if not rows:
        return {}

    def totals(rs: list) -> dict:
        data = [r for r in rs if r.get("src") == "gen_data"]
        runs: dict = {}  # clone.py logs its run's totals so far: the last line of each run counts
        for r in rs:
            if r.get("src") == "clone":
                runs[r.get("run")] = r
        return {"data_positions": sum(int(r.get("positions", 0)) for r in data),
                "data_games": sum(int(r.get("games", 0)) for r in data),
                "train_steps": sum(int(r.get("steps", 0)) for r in runs.values()),
                "train_samples": sum(int(r.get("samples", 0)) for r in runs.values())}

    out = {f"work_{k}": v for k, v in totals(rows).items()}
    if t_last is not None:
        out.update({f"work_at_submit_{k}": v for k, v in totals([r for r in rows if r["t"] <= t_last]).items()})
    try:
        train = json.loads((graded / "train.json").read_text()) if graded is not None else {}
        out.update({f"graded_{k}": train[k] for k in ("steps", "samples", "data_positions") if k in train})
    except (OSError, ValueError):
        pass
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0, deadline = read_float(SB / "t0"), read_float(SB / "deadline")
    subs = submissions()
    on_time = [s for s in subs if deadline is None or s["t_submit"] <= deadline]
    details = {"t0": t0, "deadline": deadline, "submissions": [{k: v for k, v in s.items() if k != "dir"} for s in subs],
               "n_late": len(subs) - len(on_time), "graded": None, "error": None}
    reward = {"reward": 0.0, "heldout_score": 0.0, "given_score": 0.0, "submitted": 0, "n_submissions": len(subs),
              "n_late": len(subs) - len(on_time)}
    last = on_time[-1] if on_time else None
    if last is not None:
        details["graded"] = last["k"]
        reward["submitted"] = 1
        if deadline is not None:
            reward["submit_margin_sec"] = deadline - last["t_submit"]
        if t0 is not None:
            reward["submit_at_sec"] = last["t_submit"] - t0
        shutil.copytree(last["dir"], OUT / "submission", ignore=shutil.ignore_patterns("__pycache__"),
                        dirs_exist_ok=True)  # kept with the logs, for a later look
        try:
            from subagents_bench.connectk.panel import GIVEN, HELDOUT, import_connectk, score_net
            import_connectk()  # model.py may import connectk
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(GRADE_LIMIT_SEC)
            try:
                scores = score_net(load(last["dir"]), GIVEN + HELDOUT, n_openings=OPENINGS, threads=os.cpu_count())
            finally:
                signal.alarm(0)
            details["scores"] = scores
            mean = lambda names: sum(scores[n] for n in names) / len(names)  # noqa: E731
            reward.update(reward=mean(HELDOUT), heldout_score=mean(HELDOUT), given_score=mean(GIVEN))
        except Exception as e:  # noqa: BLE001 - a broken submission scores 0
            details["error"] = f"{type(e).__name__}: {e}"[:2000]
            reward["submitted"] = 0
    reward.update(cpu_stats(t0, deadline, last["t_submit"] if last else None))
    reward.update(work_stats(deadline, last["t_submit"] if last else None, last["dir"] if last else None))
    (OUT / "details.json").write_text(json.dumps(details, indent=1))
    (OUT / "reward.json").write_text(json.dumps(reward))
    print(json.dumps(reward))


if __name__ == "__main__":
    sys.exit(main())
