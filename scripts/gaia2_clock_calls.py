"""When the agent calls SystemApp__get_current_time, per arm: calls per session, by 30 s of session time, in the
first step, and right after a wait.

Usage: .venv/bin/python scripts/gaia2_clock_calls.py LABEL=JOB_ARM_DIR [LABEL=JOB_ARM_DIR ...]
e.g.  notime_kept=jobs/gaia2_time_notime-deepseek-v4.1-flash-1017/gaia2_time_notime-deepseek-v4.1-flash-1017__r1__single_notime_appsclock
"""
import collections
import json
import statistics
import sys
from pathlib import Path

CLOCK = "SystemApp__get_current_time"


def lines(p):
    return [json.loads(x) for x in p.read_text().split("\n") if x.strip()]


for arg in sys.argv[1:]:
    label, arm = arg.split("=", 1)
    times, per, first, later, after_wait = [], [], 0, 0, 0
    for d in sorted(Path(arm).glob("*/agent")):
        inbox = lines(d / "inbox.jsonl")
        if not inbox:
            continue
        t0 = inbox[0]["t_delivered"]
        c = [x["t_start"] - t0 for x in lines(d / "tools.jsonl") if x["name"] == CLOCK]
        times += c
        per.append(len(c))
        steps = lines(d / "steps.jsonl")
        first += bool(steps) and CLOCK in steps[0]["tool_names"]
        for a, b in zip(steps, steps[1:]):
            if CLOCK in b["tool_names"]:
                later += 1
                after_wait += "wait" in a["tool_names"]
    if not per:
        print(label, "no sessions")
        continue
    bins = collections.Counter(int(t // 30) for t in times)
    print(f"== {label}: {len(per)} sessions, {len(times)} clock calls ({len(times) / len(per):.1f}/session), "
          f"in the first step {first}, later steps with one {later} ({after_wait} right after a wait)")
    if times:
        print(f"   first 30 s {sum(t < 30 for t in times) / len(times):.0%}, median {statistics.median(times):.0f} s; "
              "by 30 s: " + " ".join(f"{30 * k}:{bins[k]}" for k in sorted(bins)))
