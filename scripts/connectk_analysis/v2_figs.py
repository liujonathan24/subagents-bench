"""v2 figures in the lab template. Run from the repo root after v2_analysis.py:
  .venv/bin/python scripts/connectk_analysis/v2_figs.py OUT_DIR   (reads OUT_DIR/v2_sessions.csv)"""
import csv, sys
from pathlib import Path
from subagents_bench.connectk.plots import style, _strip, COLOR, MARKER, LABEL

out = Path(sys.argv[1])
CONDS = ["base", "clock", "posts", "events"]
num = lambda v: float(v) if v not in ("", None) else None
rows = []
for r in csv.DictReader(open(out / "v2_sessions.csv")):
    rows.append({"condition": r["condition"], "round": int(r["round"]), "heldout": num(r["heldout"]),
                 "used_share": num(r["used_share"]),
                 "data": (num(r["work_data_positions"]) or 0) / 1e6,
                 "gdata": (num(r["work_at_submit_data_positions"]) or 0) / 1e6,
                 "gsteps": (num(r["work_at_submit_train_steps"]) or 0) / 1e3})
plt = style()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (k, t) in zip(axes, [("heldout", "Held-out score"), ("used_share", "Share of the budget used"),
                             ("data", "Positions generated (M)")]):
    _strip(ax, rows, k, CONDS)
    ax.set_title(t)
    ax.tick_params(axis="x", labelsize=14)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(out / f"v2_scores.{ext}", bbox_inches="tight", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, (k, t) in zip(axes, [("gdata", "Positions by the last submission (M)"),
                             ("gsteps", "Training steps by the last submission (k)")]):
    for c in CONDS:
        pts = [(r[k], r["heldout"]) for r in rows if r["condition"] == c and r[k] is not None and r["heldout"] is not None]
        if pts:
            ax.scatter(*zip(*pts), s=100, color=COLOR[c], marker=MARKER[c], alpha=0.9, edgecolors="white",
                       linewidths=1.5, label=LABEL[c], zorder=3)
    ax.set_xlabel(t)
    ax.grid(True, linestyle="--")
axes[0].set_ylabel("Held-out score")
axes[0].legend(loc="lower right", fontsize=16)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(out / f"v2_work.{ext}", bbox_inches="tight", dpi=150)
print("wrote", out / "v2_scores.png", out / "v2_work.png")
