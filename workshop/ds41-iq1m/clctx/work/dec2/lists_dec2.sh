#!/bin/bash
# lists_dec2.sh : launch lists of merge-dec2 (dec2b/) with the switches a pass really gets from the environment (tests/test_spec_masks.cpp MODULES OUT POS ROWS), 1 to 6 rows:
#  default  both variables unset               against 231dd77c (dec1b/) with ship-row1 / ship-rows, normal and p8 matrices: byte-identical
#  back     VJ_SPEC_OPT_M1/M6=staging           against 231dd77c with 0x2000df597ffa / 0x20005f5b5ffa: byte-identical
#  staging  the same step of staging aefa3c7f (its own recorder over both engines): same launches, order, copies; without the host's own accesses, addresses by order of appearance
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; C=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/dec2; D=$T/dec2b; L=$D/l; export TMPDIR=$T/tmp T C S D L; mkdir -p $L; G=$T/gbuild-ship/generated
[ "$(cat $D/commit)" = "$(git -C $S rev-parse HEAD)" ] && [ ! -s $D/diff ] || { echo "build is of another commit"; exit 1; }
r(){ (cd $1; g++ -std=c++17 -O1 -g -fopenmp -fno-access-control -I$2 -I$1 -I$1/include -I$1/tools -I/usr/include/libdrm -o $L/$5 $3 $4 -lpthread -ldl 2>&1 | grep -E " error|undefined" | head -3); [ -x $L/$5 ] || echo "recorder $5 missing"; }
r $S $G $S/tests/test_spec_masks.cpp "$D/list/backend.o $D/list/rest.a" new & r $T/dec1 $G $T/dec1/tests/test_spec_masks.cpp "$T/dec1b/list/backend.o $T/dec1b/list/rest.a" old &
r $C/merge $C/gbuild-m/generated $C/merge/tests/test_iq_long_chain.cpp "$C/m2/list/backend.o $C/m2/list/rest.a" stag & r $S $G $C/merge/tests/test_iq_long_chain.cpp "$D/list/backend.o $D/list/rest.a" cand_s & wait
one(){ local p=$1 m=$2 k=$1.$2 r="$1 $2:"; E="VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 VJ_FLOW_OPT=0x20005f5b5ffa"
 g(){ local w=$1 n=$2 mod=$3; shift 3; env $E "$@" timeout 400 setarch -R $L/$w $mod $L/$k.$n.tsv $p $m >/dev/null 2>$L/$k.$n.err || echo "$k $n FAILED $(tail -1 $L/$k.$n.err | cut -c1-160)"; }
 c(){ cmp -s $L/$k.$1.tsv $L/$k.$2.tsv && cmp -s $L/$k.$1.tsv.buf $L/$k.$2.tsv.buf && [ -s $L/$k.$1.tsv ] && echo byte-identical || echo DIFFERENT; }
 g new a $D/mod; g old b $T/dec1b/mod VJ_SPEC_OPT_M1=ship-row1 VJ_SPEC_OPT_M6=ship-rows; r+=" default $(c a b);"
 g new e $D/mod VJ_IQ_DENSE_P8=1; g old f $T/dec1b/mod VJ_IQ_DENSE_P8=1 VJ_SPEC_OPT_M1=ship-row1 VJ_SPEC_OPT_M6=ship-rows; r+=" default p8 $(c e f);"
 g new h $D/mod VJ_SPEC_OPT_M1=staging VJ_SPEC_OPT_M6=staging; g old i $T/dec1b/mod VJ_SPEC_OPT_M1=0x2000df597ffa VJ_SPEC_OPT_M6=0x20005f5b5ffa; r+=" back $(c h i) (default against back: $(c a h));"
 local x=$([ $m = 1 ] && echo $((0x2000df597ffa)) || echo $((0x20005f5b5ffa))); for w in stag cand_s; do env $E timeout 400 setarch -R $L/$w $([ $w = stag ] && echo $C/m2/mods || echo $D/mod) $L/$k.$w.tsv $p $m $x >/dev/null 2>&1; grep -v "^host.access" $L/$k.$w.tsv > $L/$k.$w.h; done
 r+=" staging $(python3 -I $C/listcmp.py $L/$k.stag.h $L/$k.cand_s.h), $(python3 -I $S/tests/same_math.py $L/$k.stag.tsv.buf $L/$k.cand_s.tsv.buf --copies 2>&1 | tail -1 | cut -c1-48)"; rm -f $L/$k.*; echo "$r"; }
export -f one; for p in 1200 12480 262336 1047744; do for m in 1 2 3 4 5 6; do echo $p $m; done; done | xargs -P5 -L1 bash -c 'one $0 $1' | sort -V; echo LISTSDONE
