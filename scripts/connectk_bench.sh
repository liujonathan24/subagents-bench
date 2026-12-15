#!/usr/bin/env bash
# Timed training runs with no agent, each in its own Prime CPU sandbox (subagents_bench.connectk.bench).
#
#   scripts/connectk_bench.sh OUT_DIR CORES SEEDS [MINUTES] [OPPONENTS]
#   scripts/connectk_bench.sh data/connectk/pilot_cores "2 4 8" "0 1 2 3 4" 10 all
#
# Runs every (cores, seed) pair at once: creates a sandbox (IMAGE, 2 GB per core, at least 4 GB, MINUTES + 40 minute
# timeout), installs numpy and CPU torch, trains for MINUTES (default 10) against OPPONENTS (all | given; default
# given), scores the network against the bots, downloads OUT_DIR/c<cores>_s<seed>.json and the training log, and
# deletes the sandbox. Needs the prime CLI logged in. The Connect-k code is third_party/connect-k (CONNECTK_DIR to override).
#
# Passed to the bench (subagents_bench/connectk/bench.py): STARTER, CONFIG, NET, CHECKPOINT_EVERY, CURVE_OPENINGS,
# VARIANTS, VARIANT_SHARE. INIT_FILE=PATH uploads weights to start from; SAVE_WEIGHTS=1 downloads the trained
# weights next to the result (<tag>.pt).
# IMAGE: the sandbox image (default python:3.11; the task image prime/jonathanliu/connectk-train:v1 has torch, so
# setup installs nothing). TAG: a prefix for the result names (one oracle setting per TAG).
#   STARTER=1 CHECKPOINT_EVERY=60 TAG=floor scripts/connectk_bench.sh data/connectk/floor 4 "0 1 2" 20
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:?OUT_DIR}"; CORES_LIST="${2:?CORES}"; SEEDS="${3:?SEEDS}"; MINUTES="${4:-10}"; OPPONENTS="${5:-given}"
CK="${CONNECTK_DIR:-$ROOT/third_party/connect-k}"
IMAGE="${IMAGE:-python:3.11}"; TAG="${TAG:-}"
PASS=""
INIT_FILE="${INIT_FILE:-}"; SAVE_WEIGHTS="${SAVE_WEIGHTS:-}"
[ -n "$INIT_FILE" ] && PASS="$PASS INIT=/work/init.pt"
[ -n "$SAVE_WEIGHTS" ] && PASS="$PASS SAVE=/work/weights.pt"
for v in STARTER CONFIG NET CHECKPOINT_EVERY CURVE_OPENINGS VARIANTS VARIANT_SHARE; do
  [ -n "${!v:-}" ] && PASS="$PASS $v=$(printf %q "${!v}")"
done
export PRIME_DISABLE_VERSION_CHECK=1
mkdir -p "$OUT/logs"
OUT="$(cd "$OUT" && pwd)"
TAR="$(mktemp -d)/bench.tgz"
COPYFILE_DISABLE=1 tar czf "$TAR" --exclude=_build --exclude=__pycache__ \
  -C "$CK" connectk organizer/__init__.py organizer/heldout.py organizer/strong.c \
  -C "$ROOT" subagents_bench/__init__.py subagents_bench/connectk
SETUP='set -e; mkdir -p /work && cd /work && tar xzf /tmp/bench.tgz
python -c "import torch, numpy" 2>/dev/null || {
  python -m pip install -q --no-cache-dir numpy
  python -m pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu; }
python -c "from connectk.core import get_game, _compile; _compile(get_game(\"connect5\"))"
echo SETUP_OK'

run_one() {
  local c=$1 s=$2 tag="${TAG:+${TAG}_}c$1_s$2" mem=$(( $1 * 2 > 4 ? $1 * 2 : 4 )) id i
  id=$(prime --plain sandbox create "$IMAGE" --name "ckbench-$tag" --cpu-cores "$c" --memory-gb "$mem" \
       --timeout-minutes "$(python3 -c "print(int($MINUTES) + 40)")" -l ckbench -y 2>&1 | grep -o 'created sandbox [a-z0-9]*' | awk '{print $3}')
  [ -z "$id" ] && { echo "$tag CREATE_FAILED"; return 1; }
  for i in $(seq 1 20); do prime --plain sandbox upload "$id" "$TAR" /tmp/bench.tgz >/dev/null 2>&1 && break; sleep 5; done
  prime --plain sandbox run "$id" --timeout 900 -- bash -c "$SETUP" > "$OUT/logs/setup_$tag.log" 2>&1
  if [ -n "$INIT_FILE" ]; then
    for i in $(seq 1 10); do prime --plain sandbox upload "$id" "$INIT_FILE" /work/init.pt >/dev/null 2>&1 && break; sleep 5; done
  fi
  grep -q SETUP_OK "$OUT/logs/setup_$tag.log" || echo "$tag SETUP_FAILED"
  prime --plain sandbox run "$id" --timeout 60 -- bash -c "cd /work && CONNECTK_DIR=/work CORES=$c SEED=$s \
    MINUTES=$MINUTES OPPONENTS=$OPPONENTS OUT=/work/result.json$PASS nohup python -m subagents_bench.connectk.bench \
    > /work/train.log 2>&1 &" >/dev/null 2>&1
  echo "$tag started $(date +%H:%M:%S)"
  sleep "$(python3 -c "print(int($MINUTES * 60))")"
  for i in $(seq 1 60); do
    if prime --plain sandbox run "$id" --timeout 30 -- test -f /work/result.json >/dev/null 2>&1; then
      prime --plain sandbox download "$id" /work/result.json "$OUT/$tag.json" >/dev/null 2>&1
      break
    fi
    sleep 15
  done
  prime --plain sandbox download "$id" /work/train.log "$OUT/logs/train_$tag.log" >/dev/null 2>&1
  [ -n "$SAVE_WEIGHTS" ] && prime --plain sandbox download "$id" /work/weights.pt "$OUT/$tag.pt" >/dev/null 2>&1
  [ -f "$OUT/$tag.json" ] && echo "$tag done $(date +%H:%M:%S)" || echo "$tag NO_RESULT"
  prime --plain sandbox delete "$id" -y >/dev/null 2>&1 && echo "$tag deleted"
}

for c in $CORES_LIST; do for s in $SEEDS; do run_one "$c" "$s" & sleep 2; done; done
wait
