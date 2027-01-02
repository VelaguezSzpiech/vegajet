#!/bin/bash
# simsix.sh NEW CASE...: csa_m6_t3 against NEW (vj_ds41_iq1m_csa_six_f32); full log in six_NEW.log
. "$(dirname "$0")/../env.sh"; n=$1; shift; [ $# = 0 ] && set -- 24,60,1200,8
L=$W/csa/six_$n.log; date > $L; for c in "$@"; do IFS=, read h f p pl <<< "$c"; $R BLK=128 GRP=$((h/4*6*pl)) $F $W/csa/six $CM/mod/m14/vj_ds41_iq1m_csa_m6_f32.hsaco $W/csa/$n.hsaco $c >> $L 2>&1; echo "rc=$? case $c" >> $L; done
echo END >> $L
