#!/bin/bash
# One full retry of a freeze-interrupted emulator check, using its original snapshot.
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 JOBS=2
while ps -o stat= -p 3228380 | grep -q '^[^Z]'; do sleep 15; done
retry() {
    local label=$1 src=$2 log=${1}17.log
    if grep -q '^build exit 0,' "$log" && grep -q '^== test_q4_tp3' "$log" && ! grep -q '^merged launches agree with the separate ones' "$log"; then
        echo "Missing TP3 success marker in $log, retrying ${label}18"
        ../../fused/work/check.sh "$PWD/$src" "$PWD/${label}18" >"${label}18.log" 2>&1
    fi
}
retry merge snapmerge & a=$!
retry verify snapverify & b=$!
wait "$a" "$b"
