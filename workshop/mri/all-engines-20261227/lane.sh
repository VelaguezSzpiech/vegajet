#!/bin/bash
# lane.sh PROVIDER  (run in the lane folder): one round of a pi Astra lane, fast mode, project files preloaded from context.list.
export PI_CODEX_FAST=1 HOME=$HOME
L=$(basename "$PWD"); mkdir -p session tmp; export TMPDIR="$PWD/tmp"
{ echo "# STARTING CONTEXT, read it all before acting"; for f in $(cat context.list) NOTES.md; do [ -r "$f" ] && { echo; echo "===== FILE $f"; cat "$f"; }; done; } > CONTEXT.md
SK=(); for d in $(cat skills.list 2>/dev/null); do [ -d "$d" ] && SK+=(--skill "$d"); done
exec "$HOME/.local/bin/pi" -p --session-dir "$PWD/session" --session-id "mri1227-$L-$1" --model "$1/gpt-6.3-astra" --thinking high "${SK[@]}" --append-system-prompt "$PWD/CONTEXT.md" "$(cat prompt.txt)" </dev/null
