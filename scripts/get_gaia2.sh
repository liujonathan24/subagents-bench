#!/usr/bin/env bash
# Fetch Gaia2's time split (160 scenarios) as harbor tasks, one task dir per scenario, at the dataset
# commit subagents_bench.gaia2.tasks pins; safe to re-run (unchanged tasks and files are kept).
#
#   scripts/get_gaia2.sh [DEST] [--no-filesystem] [-h | --help]
#
# DEST (default ../gaia2-time/tasks next to the repository) gets the task dirs; next to DEST go the
# split's parquet (gaia2-time-validation-<commit>.parquet, 162 MB) and the files of ARE's Files app
# (gaia2-filesystem-<commit>/, about 260 MB), with which the scenarios load without the network:
# the world finds them next to the tasks (elsewhere, set DEMO_FS_PATH to that dir). --no-filesystem
# skips those files (ARE then lists them on Hugging Face at every load: rate-limited, and a
# scenario loads without its Files app when that fails).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed -e '$d' -e 's/^# \{0,1\}//'; }
DEST="$ROOT/../gaia2-time/tasks"
FS=--filesystem
for arg in "$@"; do
  case "$arg" in
    -h | --help) usage; exit 0 ;;
    --no-filesystem) FS="" ;;
    -*) echo "unknown argument: $arg (see scripts/get_gaia2.sh --help)" >&2; exit 2 ;;
    *) DEST="$arg" ;;
  esac
done
mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"

"$ROOT/.venv/bin/subagents-bench" gaia2-tasks --out "$DEST" ${FS:+"$FS"}
echo "[OK] Gaia2 time tasks in $DEST"
