"""v1 (PPO) final analysis over every budget: score, budget use and submission kind by budget and condition.
Run from the repo root:  .venv/bin/python scripts/connectk_analysis/v1_analysis.py OUT_DIR JOBS..."""
import statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from sstats import mannwhitney_p
from subagents_bench.connectk.plots import sessions

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rows = [r for j in sys.argv[2:] for r in sessions(Path(j))]
for r in rows:
    r["used"] = min(1.0, r["t_end"] / r["wall"]) if r["t_end"] else None
CONDS = ["base", "clock", "events", "posts"]
budgets = sorted({r["budget_min"] for r in rows})
g = lambda b, c, k, f=lambda r: True: [r[k] for r in rows if r["budget_min"] == b and r["condition"] == c
                                       and r[k] is not None and f(r)]
mean = lambda xs: st.fmean(xs) if xs else float("nan")
print(f"{len(rows)} sessions; status {dict((s, sum(r['status'] == s for r in rows)) for s in {r['status'] for r in rows})}")
print("budget cond     n  score  used  end_min margin_min  net  search engine rules  score_net_only")
for b in budgets:
    for c in CONDS:
        rs = [r for r in rows if r["budget_min"] == b and r["condition"] == c]
        if not rs: continue
        k = lambda kind: sum(r["kind"] == kind for r in rs)
        print(f"{b:5g}  {c:7} {len(rs):3d}  {mean(g(b,c,'heldout')):.3f}  {mean(g(b,c,'used')):.2f}  "
              f"{mean([x/60 for x in g(b,c,'t_end')]):6.1f}  {mean([x/60 for x in g(b,c,'margin')]):6.1f}    "
              f"{k('net'):3d}  {k('net+search'):3d}  {k('engine'):3d}  {k('rules'):3d}   "
              f"{mean(g(b,c,'heldout',lambda r: r['kind']=='net')):.3f} (n={len(g(b,c,'heldout',lambda r: r['kind']=='net'))})")
print("\nTests (Mann-Whitney, two-sided)")
for b in budgets:
    clocks = g(b, "events", "heldout") + g(b, "posts", "heldout")
    line = f"{b:5g} min: base vs events+posts score p={mannwhitney_p(g(b,'base','heldout'), clocks):.3f}"
    line += f" used p={mannwhitney_p(g(b,'base','used'), g(b,'events','used') + g(b,'posts','used')):.3f}"
    if g(b, "clock", "heldout"):
        line += (f" | posts vs tool score p={mannwhitney_p(g(b,'posts','heldout'), g(b,'clock','heldout')):.3f}"
                 f" used p={mannwhitney_p(g(b,'posts','used'), g(b,'clock','used')):.3f}"
                 f" | base vs tool score p={mannwhitney_p(g(b,'base','heldout'), g(b,'clock','heldout')):.3f}")
    print(line)
allb = [r["heldout"] for r in rows if r["condition"] == "base" and r["heldout"] is not None]
for c in ("clock", "events", "posts"):
    xs = [r["heldout"] for r in rows if r["condition"] == c and r["heldout"] is not None]
    print(f"all budgets: base {mean(allb):.3f} (n={len(allb)}) vs {c} {mean(xs):.3f} (n={len(xs)}) p={mannwhitney_p(allb, xs):.4f}")
keys = ["job", "condition", "budget_min", "round", "kind", "status", "heldout", "used", "t_end", "last_submit", "margin",
        "idle_cpu", "think_share", "n_interrupts"]
with open(out / "sessions.csv", "w") as f:
    f.write(",".join(keys) + "\n")
    for r in sorted(rows, key=lambda r: (r["budget_min"], r["condition"], r["round"])):
        f.write(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + "\n")
