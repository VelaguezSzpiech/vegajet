#!/bin/bash
# why.sh NAME WAVES [GROUPS]: one cost at a time removed
cd "$(dirname "$0")"; n=$1; w=$2; g=${3:-120}
while read k p; do echo "$k $(ADD0=1 SIM_WORKERS=6 SIM_PAR="$p" nice -n15 python3 simtool/record.py --out sim/w.jsonl -- $PWD/down_probe $PWD/sim/r_$n 1 $PWD/fix/L4.bin -- rows@vj_ds41_iq1m_down_rows_f32_iq1s:$g:$((64*w)) >/dev/null 2>&1; python3 show.py sim/w.jsonl | grep -oE "us [0-9.]+ |wait us/wave mem [0-9.]+ lds [0-9.]+" | tr '\n' ' ')"; done <<'X'
as_is {}
local_latency_0 {"lat_lds":0}
scalar_latency_0 {"lat_sm":0,"lat_sm_miss":0}
dram_latency_0 {"lat_dram":0,"lat_l2":0,"lat_l1":0}
all_latency_0 {"lat_dram":0,"lat_l2":0,"lat_l1":0,"lat_lds":0,"lat_sm":0,"lat_sm_miss":0}
valu_free {"valu_cost":0.01,"valu_gap":0}
X
