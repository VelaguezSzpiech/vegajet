#!/bin/bash
cd "$(dirname "$0")"; n=$1; w=$2; SIM_DBG=$PWD/sim/waves.txt ADD0=1 SIM_WORKERS=1 nice -n15 python3 simdbg/record.py --out sim/w.jsonl -- $PWD/down_probe $PWD/sim/r_$n 1 $PWD/fix/L4.bin -- rows@vj_ds41_iq1m_down_rows_f32_iq1s:${3:-120}:$((64*w)) 2>&1 | grep -E "DBG|rror" | head -5
