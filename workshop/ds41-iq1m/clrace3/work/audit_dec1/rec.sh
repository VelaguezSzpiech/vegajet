#!/bin/bash
# rec.sh: own recorders over own objects (-O3, same as dec1b/obj) and those of staging, chat5 and draft8. Everything is kept, nothing is normalised here; diff.py looks at the lines.
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; C=/srv/dev-bulk/builds/ds41-iq1m-clprefill; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; A=$Z/audit_dec1; L=$A/l; export TMPDIR=$Z/tmp A L T C; G=$T/gbuild-ship/generated; S=$A/src
r(){ g++ ${6-} -std=c++17 -O1 -g -fopenmp -fno-access-control -I$2 -I$1 -I$1/include -I$1/tools -I/usr/include/libdrm -o $L/$5 $3 $4 -lpthread -ldl 2>&1 | grep -E " error|undefined" | head -3; }
g++ -std=c++17 -O1 -g -fopenmp -I$G -I$S -I$S/include -I$S/tools -I/usr/include/libdrm -c $S/core/ds41_iq1m_kfd_backend.cpp -o $L/b1.o
rm -f $L/o3.a $L/o1.a; ar rcs $L/o3.a $(ls $A/obj/*.o | grep -v "kfd_runtime\|iq_prefill_decode\|iq_tile_prefill"); cp $L/o3.a $L/o1.a; ar d $L/o1.a ds41_iq1m_kfd_backend.o
r $C/merge $C/gbuild-m/generated $C/merge/tests/test_iq_long_chain.cpp "$C/m2/list/backend.o $C/m2/list/rest.a" stag & r $S $G $C/merge/tests/test_iq_long_chain.cpp "$L/b1.o $L/o1.a" cand_s &
r $S $G $S/tests/test_iq_long_chain.cpp "$L/b1.o $L/o1.a" cand & r $T/ship4 $G $S/tests/test_iq_long_chain.cpp "$T/chat5/list/backend.o $T/chat5/list/rest.a" chat5 &
r $S $G $S/tests/test_iq_long_chain.cpp $L/o3.a cand3 & r $C/st-slots $Z/gbuild/generated $S/tests/test_iq_long_chain.cpp $C/draft8/t/rest.a draft8 -DVJ_OLD_RUNTIME & wait; ls $L
g(){ env ${4:+VJ_IQ_DENSE_P8=$4} VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 timeout 400 setarch -R $L/$1 $2 $L/$k.$3.$1.tsv $p $m $5 >/dev/null 2>$L/$k.$3.$1.err || echo "$k $3 $1 rc=$?"; }
one(){ p=$1; m=$2; k=$p.$m; if [ $m = 1 ]; then live=0x2000df597ffa; ship=0x7422000df597ffa; comb=$((0x7022000df597ffa|0x8060000000000000)); else live=0x20005f5b5ffa; ship=0x476228125f5b5ffa; comb=$((0x70220005f5b5ffa|0xc060081200000000)); fi
 [ $m = 6 ] && [ $p -lt 262000 ] && { ship=$((ship&~(1<<53))); comb=$((comb&~(1<<53))); }
 g stag $C/m2/mods none "" 0; g cand_s $T/dec1b/mod none "" 0; g stag $C/m2/mods live "" $((live)); g cand_s $T/dec1b/mod live "" $((live)); g chat5 $T/chat5/mod ship "" $((ship)); g cand $T/dec1b/mod ship "" $((ship)); g chat5 $T/chat5/mod shipp8 1 $((ship)); g cand $T/dec1b/mod shipp8 1 $((ship)); g draft8 $C/draft8/mod comb 3 $comb; g cand3 $T/dec1b/mod comb 3 $comb; }
export -f g one; for p in 1200 1047744; do for m in 1 6; do echo $p $m; done; done | xargs -P4 -L1 bash -c 'one $0 $1'; echo RECDONE
