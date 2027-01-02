#!/bin/bash
# whatif.sh LAYER: the same launches with one cost of the simulated card removed at a time (SIM_PAR)
cd "$(dirname "$0")"; one(){ SIM_PAR="$2" W=3 bash sim.sh probe $L 100 ../mod/m10 w$L.$1.json | grep vj_ | sed "s/^/L$L $1 /" > w$L.$1.txt; }; L=$1; export L; export -f one
while IFS='|' read a b; do one "$a" "$b" & [ $(jobs -r | wc -l) -lt 2 ] || wait -n; done <<'X'
base|{}
launch0|{"launch":0,"group_wave":0,"group":0}
memrate|{"dram":1000000,"l2":1000000}
latency|{"lat_l1":10,"lat_l2":10,"lat_dram":10,"lat_lds":8,"lat_sm":5,"lat_sm_miss":5}
arith|{"valu_cost":0.05,"valu_gap":1}
address|{"ta":0.05}
X
wait; cat w$L.*.txt
