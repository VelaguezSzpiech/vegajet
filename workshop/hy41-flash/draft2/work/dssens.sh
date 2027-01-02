#!/bin/bash
# dssens.sh PROBE NAME BIN...   which hardware part limits: k = 4 time with one part made faster at a time
cd /srv/dev/projects/hy41-flash/draft2/work; p=$1; n=$2; shift 2
r() { SIM_PAR="$2" ./dssim.sh $p $n $B >/dev/null; printf '  %-20s %s\n' "$1" "$(grep 'routes 0 k=4' down/$n.log | grep -oE '[0-9.]+ us,' | tr '\n' ' ')"; }
B="$*"; echo "$n: $B"; r base '{}'; r 'local free' '{"lds_gap":0,"lat_lds":4}'; r 'card memory x10' '{"dram":5600}'; r 'level 2 x10' '{"l2":12000}'; r 'level 1 x4' '{"l1":256}'; r 'loads faster start' '{"ta":1}'; r 'latency memory low' '{"lat_dram":60,"lat_l2":50,"lat_l1":40}'; r 'latency scalar low' '{"lat_sm":4,"lat_sm_miss":8}'; r 'l2 lat low only' '{"lat_l2":50}'; r 'arith half' '{"valu_cost":0.5,"valu_gap":0}'
