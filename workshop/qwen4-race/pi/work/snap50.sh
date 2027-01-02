#!/bin/bash
set -eu
if git diff --no-index prev50 draft50 > "$1.patch"; then exit 1; else test $? = 1; fi
cp -r draft50/. prev50/
if [[ $# -ge 2 ]]; then
 D=draft50/ops/kernels/q4 bash probe45.sh "$2"
 rg "$3" "vj_q4_$2.gate"
 python3 ../../fused/work/waves.py "vj_q4_$2.co" | rg "$3"
fi
