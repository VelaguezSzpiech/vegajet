#!/bin/bash
# tlsix.sh NEW CASE: csa_m6_t3 against NEW with the timeline of wave 0 of every group: tl/NEW.GROUPS, log tl/NEW.log
. "$(dirname "$0")/../env.sh"; n=$1; c=$2; IFS=, read h f p pl <<< "$c"; g=$((h/4*6*pl))
$R BLK=${BLK:-128} GRP=${GRP:-$g} ${T:+TIMEONLY=1} SIM_TL=$W/csa/tl/$n $F $W/csa/six $CM/mod/m14/vj_ds41_iq1m_csa_m6_f32.hsaco $W/csa/$n.hsaco $c > $W/csa/tl/$n.log 2>&1; echo "rc=$?" >> $W/csa/tl/$n.log
rm -f $W/csa/tl/$n.192 $W/csa/tl/$n.24
