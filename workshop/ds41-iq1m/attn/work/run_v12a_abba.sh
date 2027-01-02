#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/attn
P=./work/build/probe_v12a/iq_attn_m6_probe
V11D=./work/hs_m6_v11d
V12A=./work/hs_m6_v12a
first=1
for arm in "v11d_A:$V11D" "v12a_B1:$V12A" "v12a_B2:$V12A" "v11d_A2:$V11D"; do
  n=${arm%%:*}; d=${arm#*:}
  [ $first = 0 ] && sleep 8
  first=0
  echo "==================== $n ===================="
  VJ_M6_ONLY=1 $P --gpu $d || echo "FAILED $n rc=$?"
done
