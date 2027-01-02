#!/bin/bash
# check_w.sh : tests of the repair commit on stack1w
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; O=$Z/tmp/w; export TMPDIR=$Z/tmp; cd $Z/stack1w; I="-I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm"; G="nice taskset -c 0-8,12-20 g++ -std=c++17 -fopenmp -O1"
r(){ n=$1; shift; e=$1; shift; env $e timeout 900 nice taskset -c 0-8,12-20 setarch -R $O/$n "$@" > $O/$n.out 2>&1; echo "$n rc=$? $(tail -1 $O/$n.out | cut -c1-120)"; rm -f $O/$n; }
X=$(ls $Z/stack1g/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill\|kfd_backend\|iq1m_runtime'); echo "commit $(git rev-parse HEAD)"
for n in iq_prefill_flow_m6 iq_flow_m6 iq_prefill_rollback; do $G -DVEGAJET_CPU_ONLY $I tests/test_$n.cpp $X $O/ds41_iq1m_kfd_backend.o $O/ds41_iq1m_runtime.o -o $O/$n -lpthread -ldl 2>&1 | grep -E " error|undefined" | head -2; r $n A=1; done
E="VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1 VJ_IQ_DENSE_P8=3 OMP_NUM_THREADS=1"
$G -fno-access-control $I tests/test_spec_masks.cpp $O/ds41_iq1m_kfd_backend.o $O/rest.a -o $O/spec_masks -lpthread -ldl; r spec_masks "$E" $T/dec3b/mod; $G -fno-access-control $I tests/test_iq_long_chain.cpp $O/ds41_iq1m_kfd_backend.o $O/rest.a -o $O/long_chain -lpthread -ldl; r long_chain "$E" $T/dec3b/mod stop
for n in chat_run spec_pass; do $G -fno-access-control $I tests/test_$n.cpp $X $O/ds41_iq1m_kfd_backend.o $O/ds41_iq1m_runtime.o -o $O/$n -lpthread -ldl 2>&1 | grep -E " error|undefined" | head -2; r $n A=1; done; echo CHECKWDONE
