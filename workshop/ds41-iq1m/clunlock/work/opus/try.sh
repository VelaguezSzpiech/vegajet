#!/bin/bash
# try.sh NAME WAVES flags... : build rows.hip, simulate on L4 against the current kernel, print times per unit
cd "$(dirname "$0")"; n=$1; w=$2; shift 2; ./hc.sh opus/${SRC:-rows.hip} opus/r_$n -DVJ_WAVES=$w "$@" 2>&1 | grep -v "^ \|generated" | tail -8 | cut -c1-300
mkdir -p sim/r_$n; cp sim/mod/{vj_kfd_base,x0}.hsaco sim/r_$n/; cp r_$n.hsaco sim/r_$n/rows.hsaco || exit
ADD0=1 SIM_WORKERS=${T:-6} nice -n15 timeout 120 python3 simtool/record.py --out sim/r_$n.jsonl -- $PWD/down_probe $PWD/sim/r_$n 1 $PWD/fix/L4.bin -- x0@vj_ds41_iq1m_down_m6_f32_iq1s:320:256 rows@vj_ds41_iq1m_down_rows_f32_iq1s:${G:-120}:$((64*w)) 2>&1 | grep -E "FAIL|bitEq|rror" | tail -3 | sed 's#/srv.*fix/##'; python3 units.py sim/r_$n.jsonl | tail -1
