#!/bin/bash
# rebuild_same.sh: do the merged sources still give the kernel files of mod/m12 byte for byte?
cd "$(dirname "$0")"; mkdir -p mod/chk
for n in vj_ds41_iq1m_down_rows_f32_iq1s vj_ds41_iq1m_down_m6_f32_iq1s vj_ds41_iq1m_gu_row1_m6_f32_q1_0; do
SRC=$PWD/../src GATEBIN=$(dirname $(find gbuild -name vj_hsaco_gate -type f | head -1)) taskset -c 0-8,12-20 python3 buildmod.py chk $n | grep -E "FAIL|ok"
for f in mod/chk/$n*.hsaco; do cmp $f mod/m12/$(basename $f) && echo "same $(basename $f)"; done; done
