#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/attn
P=./work/build/iq_attn_m6_probe_v11
V6=./work/hs_row1_v2
V11=./work/hs_m6_v11d
first=1
for arm in "v6_raw_A:$V6" "v11d_B1:$V11" "v11d_B2:$V11" "v6_raw_A2:$V6"; do
  n=${arm%%:*}; d=${arm#*:}
  [ $first = 0 ] && sleep 10
  first=0
  echo "==================== $n ===================="
  $P --gpu $d || echo "FAILED $n rc=$?"
done
