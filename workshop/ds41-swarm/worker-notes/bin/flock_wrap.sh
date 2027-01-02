#!/usr/bin/env bash
REAL="$1"; shift
LOCKDIR=/srv/dev-bulk/vj-ds41-swarm/locks
mkdir -p "$LOCKDIR"
SLOT=$(( ($$ + RANDOM) % 2 ))
exec flock "$LOCKDIR/compile_${SLOT}.lock" "$REAL" "$@"
