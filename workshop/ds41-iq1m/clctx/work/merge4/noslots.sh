#!/bin/bash
# noslots.sh : the same candidate without the slots (c0425ca1: 6c19ce35, 32d6f026, c1ce0d9b; build merge4n), in case the measurement refuses them: tests, dry runs as before, auto slots refused for a chat.
[ -n "${FREE_BY:-}" ] || FREE_BY=1 exec python3 -I -B /srv/dev/projects/ds41-iq1m/clctx/work/free.py bash "$0" "$@" # stands still for the whole length of a card run
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$T/margin; D=$T/merge4n; A=$D; AS=$S; O=$T/chatsavef3; P=/srv/dev/projects/ds41-iq1m; export TMPDIR=/dev/shm/clctx; mkdir -p $TMPDIR $D/t; cd $S; bad=0
quiet() { while gpuq status 2>/dev/null | grep -q '"purpose"'; do sleep 10; done; }
I="-I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm"; L=$(ls $D/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill'); echo "commit $(cat $D/commit)"
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; Q=$P/dsdense/work/qual6/place/S315_draft240GiB.place; B=/srv/dev-bulk/builds/ds41-iq1m-clprefill/longctx/far/p1m; W3=$P/clrace3/work
dry() { local d=$1; shift; env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 VJ_CHAT=a1,a2\;a2,b3\;a1,a2 VJ_CHAT_CHECK=state2 VJ_CHAT_STATE=2:$B VJ_SPEC_LONG_END=285 VJ_IQ_PROMPT8=0 VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=ship-row1 VJ_SPEC_OPT_M6=ship-rows \
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 \
  VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W3/mods/body_v9 VJ_SPEC_HEAD_MODS=$W3/mods/head_v12 "$@" $d/iq --no-fallback --chat "$M" "$Q" "$(realpath $O/mod)" $P/clctx/work/chat/messages.txt 200 2>&1; echo "rc=$?"; }
same() { local a b; quiet; a=$(dry $O "$@"); b=$(dry $D "$@"); [ "$a" = "$b" ] && [[ $a == *rc=0 ]] && echo "off, $*: whole output of the dry run as before (7381bece)" || { echo "off, $*: DIFFERENT"; diff <(echo "$a") <(echo "$b") | head -5 | cut -c1-300; bad=1; }; }
no() { local name=$1 pat=$2; shift 2; o=$(dry $D "$@"); if [[ $o != *rc=0 ]] && grep -q "$pat" <<<"$o"; then echo "ok refused, $name: $(grep -m1 -i refused <<<"$o" | cut -c1-230)"; else echo "WRONG $name"; tail -4 <<<"$o" | cut -c1-300; bad=1; fi; }
echo "-- without the slots, build $(cat $A/commit)"; L=$(ls $A/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill'); cd $AS
for t in chat_run chat_save spec_pass host_cpus fixed_steps step_trace; do quiet; nice -n19 taskset -c 0-8,12-20 g++ -std=c++17 -O1 -fopenmp -DVEGAJET_CPU_ONLY -fno-access-control $I tests/test_$t.cpp $L -o $A/t/$t -lpthread -ldl 2>$TMPDIR/e || grep -m3 -E "error|undefined" $TMPDIR/e
  (timeout --foreground 7200 nice -n19 taskset -c 0-8,12-20 $A/t/$t > $A/t/$t.out 2>&1); rc=$?; [ $rc = 0 ] || bad=1; echo "test_$t rc=$rc $(tail -1 $A/t/$t.out | cut -c1-120)"; done
same VJ_IQ_DENSE_P8=1; same VJ_IQ_DENSE_P8=0; no "auto slots without the other side" "auto is for" VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=auto
rm -f $S/mock.place; [ $bad = 0 ] && echo "RESULT PASS" || echo "RESULT not passed"
