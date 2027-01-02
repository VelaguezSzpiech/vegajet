#!/bin/bash
# check_ms1.sh : all CPU tests on the commit of stack1g/ (list of clctx/work/probe/check_probe.sh plus those of the expert cache). One program at a time.
Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$Z/stack1; D=$Z/stack1g; export TMPDIR=$Z/tmp; cd $S; mkdir -p $D/t
[ "$(cat $D/commit)" = "$(git rev-parse HEAD)" ] && [ ! -s $D/diff ] && [ -z "$(git status --porcelain)" ] || { echo "build is of another commit"; exit 1; }
echo "commit $(cat $D/commit); core/ops against 44921f7f: $(git diff --stat 44921f7f -- core ops | tail -1)"
O=$(ls $D/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill'); I="-I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm"; R="nice taskset -c 0-8,12-20"
t(){ local n=$1; shift; local e=$1; shift; $R g++ -std=c++17 -O1 -fopenmp $X $I tests/$n.cpp $O -o $D/t/$n -lpthread -ldl > $D/t/$n.gcc 2>&1 || { echo "$n DOES NOT BUILD: $(grep -m1 -E 'error|undefined' $D/t/$n.gcc | cut -c1-200)"; return; }; env $e timeout 900 $R setarch -R $D/t/$n "$@" > $D/t/$n.out 2>&1; echo "$n rc=$? $(tail -1 $D/t/$n.out | cut -c1-110)"; rm -f $D/t/$n $D/t/$n.gcc; }
X="-fno-access-control"; for n in chat_run spec_pass spec_stack chat_layout prompt_tail; do t test_$n A=1; done
X="-fno-access-control -Itests"; t test_spec_room A=1; X="-fno-access-control"
E="VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1 VJ_IQ_DENSE_P8=3 OMP_NUM_THREADS=1"; Q=$O; O="$T/dec3b/list/backend.o $D/list/rest.a"; t test_spec_masks "$E" $D/mod; t test_iq_long_chain "$E" $D/mod stop
t test_chat_masks "VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa" $D/mod; O=$Q
X="-DVEGAJET_CPU_ONLY"; for n in spec_sametext step_sched spec_arms spec_replay_sides spec_long spec_hunt far_state iq_prefill_flow_m6 iq_flow_m6 iq_prefill_rollback; do t test_$n A=1; done
X="-g -fsanitize=address,undefined"; Q=$O; O=; for n in ram_reopen $(cd tests; ls test_ram_*.cpp | sed 's/test_//;s/.cpp//' | grep -v reopen); do t test_$n A=1; done; O=$Q
echo "same text reader: $(python3 -B tools/iq_sametext_read.py test 2>&1 | tail -1 | cut -c1-120)"; git status --porcelain | head -5; echo CHECKDONE
