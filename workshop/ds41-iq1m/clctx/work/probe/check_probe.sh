#!/bin/bash
# check_probe.sh : CPU checks of probeb/ (iq1m/clctx-probe). No cards.
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$T/probe; D=$T/probeb; P=/srv/dev/projects/ds41-iq1m; export TMPDIR=$T/tmp; cd $S; mkdir -p $D/dry
[ "$(cat $D/commit)" = "$(git rev-parse HEAD)" ] && [ ! -s $D/diff ] || { echo "build is of another commit"; exit 1; }
echo "core/ops against 9fa4a7b0: $(git diff --stat 9fa4a7b0 -- core ops | wc -l) lines"
O=$(ls $D/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill'); I="-I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm"
echo "== score.sh, dry"; for v in "short old-new" "short stack" "1m old-new" "1m stack"; do for p in ${PROBES:-0 1}; do n=${v// /.}.$p; VJ_SPEC_PROBE=$p BUILD=$D bash $P/clprefill/work/score.sh $v --cpu > $D/dry/$n 2>&1; echo "$v probe=$p rc=$? $(grep -c 'START PASS' $D/dry/$n) pass, $(grep -cE 'START (FAIL|refused)|FATAL|efused:' $D/dry/$n) fail; $(tail -1 $D/dry/$n | cut -c1-140)"; done; done
echo "== refusals"; o=$(VJ_SPEC_PROBE=yes BUILD=$D bash $P/clprefill/work/score.sh short old-new --cpu 2>&1); grep -E "VJ_SPEC_PROBE|dry rc" <<<"$o"
echo "== start of --chat"; bash $T/start_chat.sh probeb $S 2>&1 | grep -E "^PASS|^FAIL|^ALL|CHAT START" | cut -c1-140
echo "== tests"; t(){ local n=$1; shift; local e=$1; shift; g++ -std=c++17 -O1 -fopenmp $X $I tests/$n.cpp $O -o $D/t/$n -lpthread -ldl > $D/t/$n.gcc 2>&1 || { echo "$n DOES NOT BUILD: $(grep -m1 -E 'error|undefined' $D/t/$n.gcc | cut -c1-200)"; return; }; env $e timeout 600 setarch -R $D/t/$n "$@" > $D/t/$n.out 2>&1; echo "$n rc=$? $(tail -1 $D/t/$n.out | cut -c1-110)"; rm -f $D/t/$n $D/t/$n.gcc; }
X="-fno-access-control"; for n in chat_run spec_pass chat_layout prompt_tail; do t test_$n A=1; done
E="VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1 VJ_IQ_DENSE_P8=3 OMP_NUM_THREADS=1"; Q=$O; O="$D/list/backend.o $D/list/rest.a"; t test_spec_masks "$E" $D/mod; t test_iq_long_chain "$E" $D/mod stop
t test_chat_masks "VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa" $D/mod; O=$Q
X="-DVEGAJET_CPU_ONLY"; for n in spec_sametext step_sched spec_arms spec_replay_sides spec_long spec_hunt far_state iq_prefill_flow_m6 iq_flow_m6 iq_prefill_rollback; do t test_$n A=1; done
echo "same text reader: $(python3 -B tools/iq_sametext_read.py test 2>&1 | tail -1 | cut -c1-120)"; git status --porcelain | head -5; echo CHECKDONE
