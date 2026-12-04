#!/bin/bash
# The Connect 5 grader (docs/CONNECTK.md, *Grading*). Runs in the agent's sandbox after the session.
# Stops every Python process the agent left (training must not share the CPU with the judges), keeps the session's
# clock and CPU records, then scores the last submission made by the deadline.
pkill -9 -f python 2>/dev/null
sleep 1
mkdir -p /logs/verifier
cp /var/lib/sb/cpu.log /var/lib/sb/t0 /var/lib/sb/deadline /var/lib/sb/work.jsonl /logs/verifier/ 2>/dev/null
cd /tests && PYTHONPATH=/tests/sb CONNECTK_DIR=/tests/ck python3 /tests/grade.py
