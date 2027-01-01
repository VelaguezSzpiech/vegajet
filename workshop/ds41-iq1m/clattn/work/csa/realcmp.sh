#!/bin/bash
# realcmp.sh NEW.hsaco: csa_m1 against csa_quad on real rows and queries of layers 38, 39 (clprose survey6), heads of card 0 (0-23), 1 (24-39), 2 (40-63)
. "$(dirname "$0")/../env.sh"; echo "simulator $(tail -1 /srv/dev/projects/irongate/sim/VERSIONS | cut -c1-12) kernels vj_ds41_iq1m_csa_m1_f32 vj_ds41_iq1m_csa_quad_f32"
for f in $W/csa/real/*.fast.bin; do p=$(basename $f | cut -d. -f2); for h in "0 24" "24 16" "40 24"; do set -- $h $1; n=$((p+1)); c="$2,$n,$p,0"; [ $1 = 0 ] && c="$c 24,512,1200,0"
echo "== $(basename $f) heads from $1"; $R SIM_WORKERS=2 REALF=$f FIRST=$1 $F $W/csa/probe $CM/mod/m14/vj_ds41_iq1m_csa_m6_f32.hsaco $W/mod/a2/vj_ds41_iq1m_csa_quad_f32.hsaco $c 2>&1 | grep "PASS\|FAIL\|WARN\|reference\|rror"; done; done
