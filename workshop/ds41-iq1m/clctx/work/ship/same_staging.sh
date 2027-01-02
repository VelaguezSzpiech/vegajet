#!/bin/bash
# same_staging.sh : decode of ship1 against staging (clprefill m2/), 1 to 6 rows, four lengths, switches none | today's | today's + long context: same computing launches, kernels, sizes
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; C=/srv/dev-bulk/builds/ds41-iq1m-clprefill; D=$T/ship1; export TMPDIR=$T/tmp T C D; cd $T/ship; mkdir -p $D/s
one(){ local p=$1 m=$2 l=$([ $2 = 1 ] && echo $((0x2000df597ffa)) || echo $((0x20005f5b5ffa))) r="$1.$2:"
 for v in "none 0" "live $l" "long $((l|1<<49|1<<45|7<<56))"; do set -- $v; for s in stag new; do [ $s = stag ] && { o=$C/m2/list/order; M=$C/m2/mods; [ $m = 1 ] && o=$D/s/order_stag; } || { o=$D/list/order; M=$D/mod; }
  env VJ_IQ_DENSE_P8=0 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 timeout 300 setarch -R $o $M $D/s/$p.$m.$s.tsv $p $m $2 >/dev/null 2>$D/s/$p.$m.$s.err || echo "$p.$m $1 $s FAILED $(tail -1 $D/s/$p.$m.$s.err | cut -c1-120)"; done
  r+=" $1 $(python3 -I tests/same_math.py $D/s/$p.$m.stag.tsv.buf $D/s/$p.$m.new.tsv.buf 2>&1 | tail -1 | cut -c1-90);"; done; echo "$r"; }
export -f one
# staging's own recorder (aefa3c7f) knows the joined one-row launch; m2's is one commit older
g++ -std=c++17 -O1 -g -fopenmp -fno-access-control -I$C/merge -I$C/gbuild-m/generated -I$C/merge/include -I$C/merge/tools -I/usr/include/libdrm -o $D/s/order_stag $C/merge/tests/test_iq_long_chain.cpp $C/m2/list/backend.o $C/m2/list/rest.a -lpthread -ldl 2>&1 | grep -E " error|undefined" | head -3
for p in 1200 12480 262200 1047920; do for m in 1 2 3 4 5 6; do echo $p $m; done; done | xargs -P4 -L1 bash -c 'one $0 $1' | sort -V
