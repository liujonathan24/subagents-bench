#!/usr/bin/env bash
# Fetch the Connect-k game, its bots and its trainer at a pinned commit.
#
#   scripts/get_connectk.sh [DIR]
#
# Clones liujonathan24/connect-k (private: needs `gh auth login` or git credentials) into DIR
# (default: .cache/connect-k) and checks out CONNECTK_COMMIT. The handout is connectk/; organizer/
# holds the held-out bots (strong.c, heldout.py), which only the grader and the calibration use.
set -euo pipefail

CONNECTK_COMMIT="${CONNECTK_COMMIT:-fc45914}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${1:-$ROOT/.cache/connect-k}"

if [ ! -d "$DIR/.git" ]; then
  git clone --quiet https://github.com/liujonathan24/connect-k.git "$DIR"
fi
git -C "$DIR" fetch --quiet origin
git -C "$DIR" checkout --quiet "$CONNECTK_COMMIT"
echo "connect-k at $(git -C "$DIR" rev-parse --short HEAD) in $DIR"
