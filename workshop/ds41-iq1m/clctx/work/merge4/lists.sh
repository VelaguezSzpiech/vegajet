#!/bin/bash
# lists.sh : launch lists of one decode step, 746a6dad (source stack1s, objects of chatsavef3: core is the same) against merge4f with the switches off, 1 to 6 rows at three contexts, both forms of the matrices
# Both with the objects that are shipped (same compiler flags): the list notes the span of every host read, which depends on how the compiler copies.
[ -n "${FREE_BY:-}" ] || FREE_BY=1 exec python3 -I -B /srv/dev/projects/ds41-iq1m/clctx/work/free.py bash "$0" "$@" # stands still for the whole length of a card run
T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; C=/srv/dev-bulk/builds/ds41-iq1m-clctx; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; D=$C/merge4f; L=/dev/shm/clctx/lists; mkdir -p $L; export TMPDIR=/dev/shm/clctx; R="nice -n19 taskset -c 0-8,12-20"
b(){ (cd $1; $R g++ -std=c++17 -O1 -fopenmp -fno-access-control -I$C/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/test_spec_masks.cpp $2 $3 -o $L/$4 -lpthread -ldl 2>&1 | grep -E " error|undefined" | head -3); }
b $Z/stack1s $C/chatsavef3/obj/ds41_iq1m_kfd_backend.o $C/chatsavef3/list/rest.a G; b $C/merge4 $D/obj/ds41_iq1m_kfd_backend.o $D/list/rest.a N; cd $C/merge4
E="VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 VJ_FLOW_OPT=0x20005f5b5ffa"; ok=0
for q in 0 1; do for p in 1200 262336 1047744; do for m in 1 2 3 4 5 6; do while gpuq status 2>/dev/null | grep -q '"purpose"'; do sleep 10; done; for w in G N; do env $E VJ_IQ_DENSE_P8=$q timeout 400 $R setarch -R $L/$w $C/dec3b/mod $L/l.$w $p $m > $L/out 2>&1 || echo "$p $m $w FAILED"; done
 if [ -s $L/l.G ] && cmp -s $L/l.G $L/l.N && cmp -s $L/l.G.buf $L/l.N.buf; then ok=$((ok+1)); else echo "p8=$q $p $m DIFFERENT"; fi; n=$(wc -l < $L/l.G); rm -f $L/l.*; done; echo "p8=$q $p: last list $n lines"; done; done; echo "$ok of 36 byte-identical"; rm -rf $L
