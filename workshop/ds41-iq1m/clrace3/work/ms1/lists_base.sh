#!/bin/bash
# lists_base.sh : launch lists of one decode step, base 44921f7f (sources and objects of dec3b) against the final commit (stack1f), normal and p8 matrices
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; L=$Z/tmp/lb; mkdir -p $L/src; export TMPDIR=$Z/tmp; git -C $Z/stack1 archive 44921f7f core include ops planner models tools tests | tar x -C $L/src
b(){ (cd $1; nice taskset -c 0-8,12-20 g++ -std=c++17 -O1 -fopenmp -fno-access-control -I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/test_spec_masks.cpp $T/dec3b/list/backend.o $2 -o $L/$3 -lpthread -ldl 2>&1 | grep -E " error|undefined"); }
b $L/src $T/dec3b/list/rest.a old; b $Z/stack1 $Z/stack1f/list/rest.a new; cd $Z/stack1
E="VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 VJ_FLOW_OPT=0x20005f5b5ffa"
for q in 0 1; do for p in 1200 262336 1047744; do for m in 1 2 3 4 5 6; do for w in old new; do env $E VJ_IQ_DENSE_P8=$q timeout 400 nice taskset -c 0-8,12-20 setarch -R $L/$w $T/dec3b/mod $L/l.$w $p $m > $L/out 2>&1 || echo "$p $m $w FAILED"; done
 [ -s $L/l.old ] && cmp -s $L/l.old $L/l.new && cmp -s $L/l.old.buf $L/l.new.buf && echo "p8=$q $p $m byte-identical, lines $(wc -l < $L/l.new)" || echo "p8=$q $p $m DIFFERENT"; rm -f $L/l.*; done; done; done; rm -rf $L; echo LISTSDONE
