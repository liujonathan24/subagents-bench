"""The Gaia2 time-split table and cost-vs-pass-rate chart, with the no-timestamps version added.

Usage: .venv/bin/python scripts/gaia2_time_figure.py analysis/gaia2_time_notime-deepseek-v4.1-flash-1017 OUT_DIR

The five earlier versions' pass rates, calls and table costs are the ones already reported (batches A-F); their mean
tokens per session are fixed below. Cost per scenario uses per-token prices fitted (least squares) to the ten
original chart points, which it reproduces within 0.02 cents; the no-timestamps cost is that fit, so it carries a
dagger in the table. The no-timestamps numbers are read from the analysis of gaia2_time_notime.
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

A, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
PRICE = (0.0261, 0.0023, 0.818)  # $/M: uncached input, cached input, output (fitted)


def cost(u, c, o):  # cents per scenario
    return (u * PRICE[0] + c * PRICE[1] + o * PRICE[2]) / 1e4


# mean tokens per session (uncached input, cached input, output); k = clock tool kept, r = removed
T = {("base", "k"): [33294, 668025, 6258], ("base", "r"): [37849, 681411, 6585],
     ("posts", "k"): [45486, 1362993, 7659], ("posts", "r"): [45685, 1307108, 7551],
     ("events", "k"): [36744, 767408, 6911], ("events", "r"): [37514, 657953, 6321],
     ("events in reasoning", "k"): [32976, 708320, 5601], ("events in reasoning", "r"): [35489, 642546, 5594],
     ("hurry-up", "k"): [34297, 684703, 6441], ("hurry-up", "r"): [36134, 655391, 5941]}
P = {"base": (48.7, 44.9), "posts": (55.8, 51.9), "events": (48.1, 53.2), "events in reasoning": (56.4, 53.8),
     "hurry-up": (48.1, 54.5)}
CALLS = {"base": 21.6, "posts": 38.3, "events": 22.6, "events in reasoning": 21.9, "hurry-up": 21.5}
COST = {"base": 0.77, "posts": 1.06, "events": 0.83, "events in reasoning": 0.71, "hurry-up": 0.77}

g = pd.read_csv(A / "gaia2_conditions.csv").set_index("condition")
c = pd.read_csv(A / "calls.csv")
c["u"] = c.prompt_tokens - c.cached_tokens
per = c.groupby(["condition", "trial_name"])
s = per[["u", "cached_tokens", "completion_tokens"]].sum().groupby("condition").mean()
n = per.size().groupby("condition").mean()
for arm, k in [("single_notime_appsclock", "k"), ("single_notime_baseline", "r")]:
    T[("no timestamps", k)] = list(s.loc[arm])
P["no timestamps"] = (100 * g.loc["single_notime_appsclock", "success_rate"],
                      100 * g.loc["single_notime_baseline", "success_rate"])
CALLS["no timestamps"] = n["single_notime_appsclock"]
COST["no timestamps"] = cost(*T[("no timestamps", "k")])

best = {i: max(P, key=lambda v: P[v][i]) for i in (0, 1)}
rows = []
for v in P:
    pr = [f"{P[v][i]:.1f}\\%" for i in (0, 1)]
    pr = [f"\\textbf{{{x}}}" if best[i] == v else x for i, x in enumerate(pr)]
    dag = "$^\\dagger$" if v == "no timestamps" else ""
    sep = "\\midrule\n" if v == "no timestamps" else ""
    rows.append(f"{sep}{v:<19} & {pr[0]} & {pr[1]} & {COST[v]:.2f}\\textcent{dag} & {CALLS[v]:.1f} \\\\")
tex = ("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n& \\multicolumn{2}{c}{\\textbf{Pass rate}} & & \\\\\n"
       "\\cmidrule(lr){2-3}\n\\textbf{Version} & \\textbf{Clock tool kept} & \\textbf{Clock tool removed} & "
       "\\textbf{Cost per scenario} & \\textbf{Model calls} \\\\\n\\midrule\n" + "\n".join(rows)
       + "\n\\bottomrule\n\\end{tabular}\n")
(OUT / "table.tex").write_text(tex)
print(tex)

plt.rcParams["font.family"] = "Arial"
STYLE = {"base": ("#7b3fa0", "o"), "posts": ("#d62728", "v"), "events": ("#2ca02c", "^"),
         "events in reasoning": ("#1f77b4", "s"), "hurry-up": ("#ff7f0e", "D"), "no timestamps": ("#555555", "P")}
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for v, (col, m) in STYLE.items():
    xk, xr = cost(*T[(v, "k")]), cost(*T[(v, "r")])
    yk, yr = P[v]
    ax.plot([xk, xr], [yk, yr], ls="--", color=col, lw=1, alpha=.6, zorder=1)
    ax.scatter(xk, yk, marker=m, s=80, color=col, zorder=3, label=f"{v} (kept)")
    ax.scatter(xr, yr, marker=m, s=80, facecolors="white", edgecolors=col, linewidths=1.6, zorder=3,
               label=f"{v} (removed)")
ax.set_xlabel("Cost per scenario (¢)")
ax.set_ylabel("Pass rate (%)")
ax.grid(alpha=.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), frameon=False, fontsize=8.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"cost_vs_pass.{ext}", dpi=200)
