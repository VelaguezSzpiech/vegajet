#!/bin/bash
# q1.sh NAME LAYER flags: build the Q1_0 row kernel, simulate one layer, compare with gu_m6z of the same layer
cd "$(dirname "$0")"; n=$1; l=$2; shift 2; ./hc.sh opus/q1_rows.hip opus/$n "$@" 2>&1 | grep -E "error|vgpr"; python3 ../../src/tools/vj_strict_gate.py $n.hsaco | tail -1; export SIM_WORKERS=${W:-2} SIM_MEM_GB=3
[ -s sim/q1old$l.bin ] || { OUT=$PWD/sim/q1old$l.bin nice -n17 python3 simb75/record.py --summary sim/q1old$l.json --out sim/q1old.jsonl -- ./q1_probe q1_old.hsaco vj_ds41_iq1m_gu_m6z_f32_q1_0 0 0 256 fix/L$l.bin 2>&1 | grep -iE "fail|error"; }
rm -f sim/$n.bin; OUT=$PWD/sim/$n.bin nice -n17 python3 simb75/record.py --summary sim/$n.json --out sim/$n.jsonl -- ./q1_probe $n.hsaco vj_ds41_iq1m_gu_rows_f32_q1_0 ${G:-108} 1 ${B:-1024} fix/L$l.bin 2>&1 | grep -iE "fail|error"; cmp sim/$n.bin sim/q1old$l.bin && echo same; python3 units.py sim/$n.jsonl
