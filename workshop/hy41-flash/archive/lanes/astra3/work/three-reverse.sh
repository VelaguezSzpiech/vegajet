#!/bin/bash
set -eu
export HY_BUILDS=/srv/dev-bulk/builds/hy41 OPENBLAS_NUM_THREADS=1 ROW_ORDER=3210
for v in "$@"; do
 echo "$v"
 python3 -B ../src/tools/hy41_climb_down.py "$v" "${v:1:2}"
 python3 -B ../src/tools/hy41_climb_score.py "$v"
done
