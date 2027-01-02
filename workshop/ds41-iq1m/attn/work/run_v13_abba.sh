#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/attn
P=./work/build/probe_v12a/iq_attn_m6_probe
V12=./work/hs_m6_v12a
V13=./work/hs_m6_v13
first=1
for arm in "v12a_A:$V12" "v13_B1:$V13" "v13_B2:$V13"; do
  n=${arm%%:*}; d=${arm#*:}
  [ $first = 0 ] && sleep 8
  first=0
  echo "==================== $n ===================="
  VJ_ROW1_ONLY=1 $P --gpu $d || echo "FAILED $n rc=$?"
done
