#!/bin/bash
# lists_gw.sh : launch lists of one decode step. A: stack1f against stack1g (chat line only), B: stack1g against stack1w (kept weights). Core objects compared byte for byte.
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; L=$Z/tmp/gw; mkdir -p $L/f; export TMPDIR=$Z/tmp; git -C $Z/stack1 archive 94e42954 core include ops planner models tools tests | tar x -C $L/f
for o in $Z/stack1g/obj/*.o; do n=$(basename $o); cmp -s $o $Z/stack1f/obj/$n || echo "object differs f/g: $n"; done; cmp $T/dec3b/list/rest.a $Z/stack1g/list/rest.a >/dev/null; for a in f g; do (mkdir -p $L/r$a; cd $L/r$a; ar x $Z/stack1$a/list/rest.a); done; diff -rq $L/rf $L/rg && echo "rest.a f/g: every object equal"
b(){ (cd $1; nice taskset -c 0-8,12-20 g++ -std=c++17 -O1 -fopenmp -fno-access-control -I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/test_spec_masks.cpp $2 $3 -o $L/$4 -lpthread -ldl 2>&1 | grep -E " error|undefined" | head -3); }
b $L/f $T/dec3b/list/backend.o $Z/stack1f/list/rest.a F; b $Z/stack1 $T/dec3b/list/backend.o $Z/stack1g/list/rest.a G; b $Z/stack1w $Z/tmp/w/ds41_iq1m_kfd_backend.o $Z/tmp/w/rest.a W; cd $Z/stack1
E="VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 VJ_FLOW_OPT=0x20005f5b5ffa"
for q in 0 1; do for p in 1200 262336 1047744; do for m in 1 2 3 4 5 6; do for w in F G W; do env $E VJ_IQ_DENSE_P8=$q timeout 400 nice taskset -c 0-8,12-20 setarch -R $L/$w $T/dec3b/mod $L/l.$w $p $m > $L/out 2>&1 || echo "$p $m $w FAILED"; done
 c(){ [ -s $L/l.$1 ] && cmp -s $L/l.$1 $L/l.$2 && cmp -s $L/l.$1.buf $L/l.$2.buf && echo byte-identical || echo DIFFERENT; }; echo "p8=$q $p $m: f/g $(c F G), g/w $(c G W), lines $(wc -l < $L/l.G)"; rm -f $L/l.*; done; done; done; rm -rf $L
echo LISTSDONE
