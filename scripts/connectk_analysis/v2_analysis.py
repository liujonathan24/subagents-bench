"""v2 (imitation) analysis: score, budget use and the work record by condition.
Run from the repo root:  .venv/bin/python scripts/connectk_analysis/v2_analysis.py jobs/connectk_imitate OUT_DIR
"""
import json, statistics, sys
from pathlib import Path
from itertools import combinations

sys.path.insert(0, str(Path(__file__).parent))
from sstats import mannwhitney_p, spearman
from subagents_bench.connectk.plots import sessions

jobs, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rows = sessions(jobs)
for r in rows:
    trial = next(Path(jobs).glob(f"{r['job']}/*/verifier"), None)
    rw = json.loads((trial / "reward.json").read_text()) if trial and (trial / "reward.json").is_file() else {}
    for k, v in rw.items():
        if k.startswith(("work_", "graded_")):
            r[k] = v
    r["used_share"] = r["t_end"] / r["wall"]

keys = ["job", "condition", "round", "status", "kind", "heldout", "used_share", "last_submit", "margin",
        "work_data_positions", "work_train_steps", "work_at_submit_data_positions", "work_at_submit_train_steps",
        "graded_steps", "graded_data_positions", "idle_cpu", "think_share"]
with open(out / "v2_sessions.csv", "w") as f:
    f.write(",".join(keys) + "\n")
    for r in sorted(rows, key=lambda r: (r["condition"], r["round"])):
        f.write(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + "\n")

def m(xs):
    xs = [x for x in xs if x is not None]
    return (statistics.fmean(xs), len(xs)) if xs else (float("nan"), 0)

conds = ["base", "events", "posts", "clock"]
by = {c: [r for r in rows if r["condition"] == c] for c in conds}
print(f"{len(rows)} sessions")
print(f"{'cond':7} {'n':>3} {'heldout':>8} {'used':>6} {'lastsub':>8} {'data_pos(M)':>11} {'steps(k)':>9} {'steps@sub(k)':>15}")
for c in conds:
    rs = by[c]
    h, n = m([r["heldout"] for r in rs])
    print(f"{c:7} {n:3d} {h:8.3f} {m([r['used_share'] for r in rs])[0]:6.2f} "
          f"{m([(r['last_submit'] or 0)/60 for r in rs])[0]:8.1f} "
          f"{m([(r.get('work_data_positions') or 0)/1e6 for r in rs])[0]:11.2f} "
          f"{m([(r.get('work_train_steps') or 0)/1e3 for r in rs])[0]:9.1f} "
          f"{m([(r.get('work_at_submit_train_steps') or 0)/1e3 for r in rs])[0]:15.1f}")
print("\nMann-Whitney (heldout, two-sided)")
for a, b in combinations(conds, 2):
    xa = [r["heldout"] for r in by[a] if r["heldout"] is not None]
    xb = [r["heldout"] for r in by[b] if r["heldout"] is not None]
    if len(xa) >= 3 and len(xb) >= 3:
        print(f"  {a} vs {b}: p = {mannwhitney_p(xa, xb):.3f}")
ok = [r for r in rows if r["heldout"] is not None and r.get("work_at_submit_train_steps") is not None]
if len(ok) >= 5:
    for k in ("work_at_submit_train_steps", "work_at_submit_data_positions", "work_data_positions", "used_share"):
        xs = [(r.get(k) or 0) for r in ok]
        rho, p = spearman(xs, [r["heldout"] for r in ok])
        print(f"Spearman heldout ~ {k}: rho = {rho:.2f}, p = {p:.3f} (n={len(ok)})")
