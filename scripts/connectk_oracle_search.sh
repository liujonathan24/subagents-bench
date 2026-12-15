#!/usr/bin/env bash
# The oracle search (docs/CONNECTK.md, *Oracle and floor*): training settings x seeds, 10 minutes each on 4 cores,
# in Prime sandboxes from the task image, each with a learning curve (a copy scored every 60 s, 25 openings).
# The best setting is the oracle. The starter is then set to a weaker setting from the same table, so its runs are
# the floor.
#
#   scripts/connectk_oracle_search.sh [OUT_DIR] [SEEDS] [MINUTES] [WAVE]
#   scripts/connectk_oracle_search.sh data/connectk/oracle_search "0 1 2 3 4" 10 4
#
# WAVE settings run at once (WAVE x seeds sandboxes). ONLY="name ..." runs only those settings.
# Results: OUT_DIR/<setting>_c4_s<seed>.json.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-data/connectk/oracle_search}"; SEEDS="${2:-0 1 2 3 4}"; MINUTES="${3:-10}"; WAVE="${4:-4}"
export IMAGE="${IMAGE:-prime/jonathanliu/connectk-train:v1}" CHECKPOINT_EVERY=60 CURVE_OPENINGS=25

# name | CONFIG (over notebook_a's settings against the 5 given bots) | NET | STARTER
SETTINGS=(
  'default|{}||'
  'lr3e-3|{"lr": 3e-3}||'
  'envs512|{"n_envs": 512}||'
  'ent003|{"ent_coef": 0.003}||'
  'selfplay|{"self_play": 0.3}||'
  'hard_mix|{"opponents": {"threats": 2.0, "turtle": 2.0, "stacker": 1.0, "rusher": 1.0, "sloppy": 1.0}}||'
  'hidden256|{}|{"hidden": 256}|'
  'starter_v1|||1'
)

run_setting() {
  IFS='|' read -r name config net starter <<< "$1"
  CONFIG="$config" NET="$net" STARTER="$starter" TAG="$name" \
    "$ROOT/scripts/connectk_bench.sh" "$OUT" 4 "$SEEDS" "$MINUTES" given
}

i=0
for s in "${SETTINGS[@]}"; do
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" ${s%%|*} "* ]]; then continue; fi
  run_setting "$s" &
  i=$((i + 1))
  if [ $((i % WAVE)) -eq 0 ]; then wait; fi
done
wait
echo "oracle search done: $(ls "$OUT"/*.json 2>/dev/null | wc -l) results in $OUT"
