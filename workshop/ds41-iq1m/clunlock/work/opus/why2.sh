#!/bin/bash
cd "$(dirname "$0")"; n=$1; w=$2
while read k p; do echo "$k $(ADD0=1 SIM_WORKERS=6 SIM_PAR="$p" nice -n15 python3 simtool/record.py --out sim/w.jsonl -- $PWD/down_probe $PWD/sim/r_$n 1 $PWD/fix/L4.bin -- rows@vj_ds41_iq1m_down_rows_f32_iq1s:120:$((64*w)) >/dev/null 2>&1; python3 units.py sim/w.jsonl | grep -oE "us [0-9.]+ |address.*alu [0-9.]+" | tr '\n' ' ')"; done <<'X'
l1_rate_free {"l1":1e9}
dram_l2_free {"dram":1e9,"l2":1e9}
address_low {"ta":0.1}
branch_0 {"branch":4}
gap_0 {"valu_gap":4,"lds_gap":4,"vm_gap":4}
all_mem {"l1":1e9,"dram":1e9,"l2":1e9,"ta":0.1,"lat_l1":0,"lat_l2":0,"lat_dram":0}
X
