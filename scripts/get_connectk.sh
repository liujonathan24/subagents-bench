#!/usr/bin/env bash
# MAINTAINERS ONLY. Copy the Connect-k files that subagents-bench uses into third_party/connect-k again, from the
# private source repository at a pinned commit. Nobody needs this to run the study: the files are already vendored.
#
#   CONNECTK_COMMIT=fc45914 scripts/get_connectk.sh
#
# Needs read access to liujonathan24/connect-k (`gh auth login` or git credentials).
set -euo pipefail

CONNECTK_COMMIT="${CONNECTK_COMMIT:-fc45914}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party/connect-k"
FILES=(connectk organizer/__init__.py organizer/heldout.py organizer/strong.c)

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
git clone --quiet https://github.com/liujonathan24/connect-k.git "$TMP/src"
git -C "$TMP/src" checkout --quiet "$CONNECTK_COMMIT"
rm -rf "$DEST/connectk" "$DEST/organizer"
git -C "$TMP/src" archive "$CONNECTK_COMMIT" "${FILES[@]}" | tar -x -C "$DEST"
echo "third_party/connect-k now holds connect-k at $(git -C "$TMP/src" rev-parse --short HEAD); update its README if the commit changed"
