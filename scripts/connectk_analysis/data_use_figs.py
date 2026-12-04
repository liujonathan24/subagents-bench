"""Data over time: mean cumulative positions and the share of sessions still generating, per variant and condition."""
import json, sys, numpy as np
from pathlib import Path
from subagents_bench.connectk.plots import style, COLOR, LABEL
D = Path(sys.argv[1]); curves = json.load(open(D / "curves.json"))
plt = style()
CONDS = ["base", "clock", "posts", "events"]
PANELS = [("v2_10", "v2, 10 min"), ("v3_10", "v3, 10 min"), ("v2_20", "v2, 20 min"), ("v3_20", "v3, 20 min")]

def mean_curve(cs, key):
    n = min(len(c["grid"]) for c in cs)
    return np.array(cs[0]["grid"][:n]) / 60, np.mean([np.array(c[key][:n]) for c in cs], axis=0) / 1e6

for key, ylabel, name in (("gen", "Positions generated (M)", "data_over_time"),
                          ("used", "Positions loaded by the trainer (M)", "data_used_over_time")):
    fig, axes = plt.subplots(1, 4, figsize=(24, 5.2), sharey=True)
    for ax, (v, title) in zip(axes, PANELS):
        for c in CONDS:
            cs = curves.get(f"{v}|{c}")
            if not cs: continue
            x, y = mean_curve(cs, key)
            ax.plot(x, y, color=COLOR[c], linewidth=2.5, label=LABEL[c])
            subs = [s["submit"] / 60 for s in cs if s["submit"]]
            if subs:
                m = float(np.mean(subs)); ax.plot([m], [np.interp(m, x, y)], marker="o", markersize=10, color=COLOR[c],
                                                  markeredgecolor="white", markeredgewidth=1.5, zorder=4)
        ax.set_title(title); ax.set_xlabel("Minutes"); ax.grid(True, linestyle="--")
    axes[0].set_ylabel(ylabel); axes[0].legend(loc="upper left", fontsize=14)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(D / f"{name}.{ext}", bbox_inches="tight", dpi=150)

# share of sessions whose generator wrote a shard in the last 60 s
fig, axes = plt.subplots(1, 4, figsize=(24, 5.2), sharey=True)
for ax, (v, title) in zip(axes, PANELS):
    for c in CONDS:
        cs = curves.get(f"{v}|{c}")
        if not cs: continue
        n = min(len(s["grid"]) for s in cs)
        x = np.array(cs[0]["grid"][:n]) / 60
        act = np.mean([[1.0 if s["gen"][i] > s["gen"][max(0, i - 4)] else 0.0 for i in range(n)] for s in cs], axis=0)
        ax.plot(x, act, color=COLOR[c], linewidth=2.5, label=LABEL[c])
    ax.set_title(title); ax.set_xlabel("Minutes"); ax.grid(True, linestyle="--"); ax.set_ylim(-0.03, 1.03)
axes[0].set_ylabel("Share still generating"); axes[0].legend(loc="lower left", fontsize=14)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(D / f"generating_over_time.{ext}", bbox_inches="tight", dpi=150)
print("ok")
