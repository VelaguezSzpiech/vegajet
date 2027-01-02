#!/bin/bash
# left2.sh, on the build of prose2 (clprefill draft2) with its switches: POS : launch lists of 1 to 6 rows at POS and POS+1, today's switches and the new ones (csarows, dense p8, gudeal, downtoks), for left.py
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; cd $T/all; D=/srv/dev-bulk/builds/ds41-iq1m-clprefill/draft2; export D; export T TMPDIR=$T/tmp
one(){ local l=$([ $2 = 1 ] && echo $((0x2000df597ffa)) || echo $((0x20005f5b5ffa))) x p8=0; x=$l; [ $3 = new ] && { x=$((l|1<<63)); p8=1; [ $2 -gt 1 ] && x=$((x|1<<53|1<<62|1<<36|1<<43|1<<33)); }
 env VJ_IQ_DENSE_P8=$p8 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 timeout 300 setarch -R $T/left2/order $D/mod $T/left2/$1.$2.$3.tsv $1 $2 $x >/dev/null 2>$T/left2/$1.$2.$3.err || echo "$1 $2 $3 FAILED $(tail -1 $T/left2/$1.$2.$3.err | cut -c1-150)"; }
export -f one; for p in "$@"; do for q in $p $((p+1)); do for m in 1 2 3 4 5 6; do for v in old new; do echo $q $m $v; done; done; done; done | xargs -P4 -L1 bash -c 'one $0 $1 $2'
