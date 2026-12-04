#!/usr/bin/env bash
# The search for a stronger starter (docs/CONNECTK.md, *A stronger starter*): candidate training recipes x seeds,
# MINUTES (default 20) each on 4 cores, in Prime sandboxes from the task image, each with a learning curve (a copy
# scored every CHECKPOINT_EVERY s, 25 openings), so one run gives the score at 10 and at 20 minutes.
#
#   scripts/connectk_starter_search.sh [OUT_DIR] [SEEDS] [MINUTES]
#   scripts/connectk_starter_search.sh data/connectk/starter_search "0 1 2" 20
#
# Every setting runs at once (settings x seeds sandboxes): keep that near 15 sandboxes, the load at which the CPU
# of a sandbox stays its own. ONLY="name ..." runs only those settings. Results: OUT_DIR/<setting>_c4_s<seed>.json
# (and .pt with SAVE_WEIGHTS=1).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-data/connectk/starter_search}"; SEEDS="${2:-0 1 2}"; MINUTES="${3:-20}"
export IMAGE="${IMAGE:-prime/jonathanliu/connectk-train:v2}" CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-120}" CURVE_OPENINGS=25

HARD='"opponents": {"threats": 2.0, "turtle": 2.0, "stacker": 1.0, "rusher": 1.0, "sloppy": 1.0}'
# name | CONFIG (over notebook_a's settings against the 5 given bots) | NET | VARIANTS | VARIANT_SHARE
SETTINGS=(
  'default|{}|||'
  "tuned|{\"n_envs\": 512, $HARD}|||"
  "tuned_sp|{\"n_envs\": 512, \"self_play\": 0.3, $HARD}|||"
  "tuned_var|{\"n_envs\": 512, $HARD}||20|0.5"
  "tuned_sp_var|{\"n_envs\": 512, \"self_play\": 0.2, $HARD}||20|0.4"
)

run_setting() {
  IFS='|' read -r name config net variants share <<< "$1"
  CONFIG="$config" NET="$net" VARIANTS="$variants" VARIANT_SHARE="$share" TAG="$name" \
    "$ROOT/scripts/connectk_bench.sh" "$OUT" 4 "$SEEDS" "$MINUTES" given
}

for s in "${SETTINGS[@]}"; do
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" ${s%%|*} "* ]]; then continue; fi
  run_setting "$s" &
done
wait
echo "starter search done: $(ls "$OUT"/*.json 2>/dev/null | wc -l) results in $OUT"
