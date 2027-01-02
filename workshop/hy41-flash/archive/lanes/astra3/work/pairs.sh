#!/bin/bash
set -eu
export HY_BUILDS=/srv/dev-bulk/builds/hy41 OPENBLAS_NUM_THREADS=1
out=$HY_BUILDS/astra3/$1; shift
for f in "$@"; do
 python3 -B ../src/tools/hy41_climb_pairs.py ../../astra2/src/tools/hy41_score_v2.py "$out" "$f"
done
