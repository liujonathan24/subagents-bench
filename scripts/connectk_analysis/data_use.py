"""Data generated and used over time, per session, from verifier/work.jsonl.
Usage: python data_use.py OUT LABEL=JOBS_DIR ...   writes OUT/data_use.csv and OUT/curves.json"""
import json, glob, sys, csv, statistics as st, pathlib
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rows, curves = [], {}
for arg in sys.argv[2:]:
    label, jobs = arg.split("=", 1)
    for v in sorted(glob.glob(f"{jobs}/*__r*__*/*/verifier")):
        job = v.split("/")[-3]; cond = job.split("__")[-1]
        try:
            t0 = float(open(f"{v}/t0").read()); rw = json.load(open(f"{v}/reward.json"))
            budget = float(open(f"{v}/deadline").read()) - t0
        except Exception:
            continue
        W = [json.loads(l) for l in open(f"{v}/work.jsonl")] if pathlib.Path(f"{v}/work.jsonl").exists() else []
        gen = sorted((w["t"] - t0, w["positions"]) for w in W if w.get("src") == "gen_data")
        cl = sorted((w["t"] - t0, w.get("data_positions", 0), w.get("steps", 0)) for w in W if w.get("src") == "clone")
        sub = rw.get("submit_at_sec")
        # cumulative generated positions, per 15 s on [0, budget]
        grid = [i * 15 for i in range(int(budget // 15) + 1)]
        cum, k, acc = [], 0, 0
        for g in grid:
            while k < len(gen) and gen[k][0] <= g:
                acc += gen[k][1]; k += 1
            cum.append(acc)
        # what the trainer had loaded: the largest data_positions of a clone report up to that time
        used, j, best = [], 0, 0
        for g in grid:
            while j < len(cl) and cl[j][0] <= g:
                best = max(best, cl[j][1]); j += 1
            used.append(best)
        tot = sum(p for _, p in gen)
        at_sub = sum(p for t, p in gen if sub is not None and t <= sub)
        used_at_sub = max([d for t, d, _ in cl if sub is not None and t <= sub] or [0])
        last_gen = gen[-1][0] if gen else None
        first_gen = gen[0][0] if gen else None
        # time with gen_data running: span from first to last shard (shards every ~10-20 s)
        rows.append(dict(variant=label, job=job, condition=cond, budget_min=round(budget / 60),
                         heldout=rw.get("heldout_score"), submit_min=None if sub is None else sub / 60,
                         gen_total_M=tot / 1e6, gen_at_submit_M=at_sub / 1e6, trained_on_at_submit_M=used_at_sub / 1e6,
                         first_gen_min=None if first_gen is None else first_gen / 60,
                         last_gen_share=None if last_gen is None else last_gen / budget,
                         gen_rate_k_per_min=(tot / 1e3) / ((last_gen - first_gen) / 60) if gen and last_gen > first_gen else None,
                         used_fraction_at_submit=(used_at_sub / at_sub) if at_sub else None))
        curves.setdefault(f"{label}|{cond}", []).append({"grid": grid, "gen": cum, "used": used, "submit": sub})
with open(out / "data_use.csv", "w") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump(curves, open(out / "curves.json", "w"))
print(len(rows), "sessions")
