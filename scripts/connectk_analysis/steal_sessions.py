"""Per-session CPU steal share from verifier/cpu.log (/proc/stat cpu lines). Usage: steal_sessions.py JOBS... > csv"""
import sys
from pathlib import Path
print("job,steal_share,busy_share")
for jobs in sys.argv[1:]:
    for log in sorted(Path(jobs).glob("*__r*__*/*/verifier/cpu.log")):
        rows = []
        for l in log.read_text().splitlines():
            p = l.split()
            if len(p) >= 10 and p[1] == "cpu":
                rows.append(list(map(int, p[2:10])))
        if len(rows) < 2: continue
        d = [b - a for a, b in zip(rows[0], rows[-1])]; tot = sum(d) or 1
        print(f"{log.parents[2].name},{d[7]/tot:.4f},{(tot-d[3]-d[4])/tot:.4f}")
