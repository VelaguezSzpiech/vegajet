#!/bin/bash
# abl.sh: what each cost of the card model takes in the kernels of today: same launches, one cost switched off at a time (SIM_PAR)
cd "$(dirname "$0")"; mkdir -p abl; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; S=$(cat $P/SIM_SLOTS)
A[0]='base|{}'; A[1]='mem|{"dram":1e7,"l2":1e7,"l1":1e5,"lat_l1":1,"lat_l2":1,"lat_dram":1,"ta":0}'; A[2]='lat|{"lat_l1":1,"lat_l2":1,"lat_dram":1}'; A[3]='alu|{"valu_cost":0.01,"valu_gap":0}'
A[4]='wave|{"group_wave":0,"launch":0}'; A[5]='ldslat|{"lat_lds":1,"lds_gap":0}'; A[6]='memalu|{"dram":1e7,"l2":1e7,"l1":1e5,"lat_l1":1,"lat_l2":1,"lat_dram":1,"ta":0,"valu_cost":0.01,"valu_gap":0}'
R="2:med 4:med 6:med"; X=("$@")
for a in "${A[3]}" "${A[6]}"; do for x in "${X[@]}"; do n=${a%%|*}-${x% *}; [ -s abl/$n.json ] && continue
 while :; do for s in $(seq $S); do exec 9>>$P/.sim$s.lock; flock -n 9 && break 2; done; sleep 1; done
 SIM_PAR="${a#*|}" systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 env SIM_WORKERS=3 SIM_MEM_GB=4 nice -n19 taskset -c 0-8,12-20 python3 /srv/dev/projects/irongate/sim/record.py --summary abl/$n.json --out abl/$n.jsonl -- $W/b/c18/card_probe $W/mod/m20dt $P/clunlock/work/opus/fix $W/gu/routes.txt 1 + $x $R > abl/$n.log 2>&1; exec 9>&-
done; done
