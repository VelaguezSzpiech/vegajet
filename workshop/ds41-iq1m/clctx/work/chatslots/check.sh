#!/bin/bash
# check.sh : CPU comparison of chat-auto-1m: tests of the changed parts, whole dry runs of the real program with and without the switch.
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$T/chatslots; D=$T/chatslotsf2; O=$T/chatsavef3; P=/srv/dev/projects/ds41-iq1m; export TMPDIR=/dev/shm/clctx; mkdir -p $TMPDIR $D/t; cd $S; bad=0
I="-I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm"; L=$(ls $D/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill'); echo "commit $(cat $D/commit)"
for t in ram_engine ram_two_sizes spec_stack spec_room chat_run chat_save; do [ -f tests/test_$t.cpp ] || { echo "test_$t missing"; bad=1; continue; }
  nice -n19 taskset -c 0-8,12-20 g++ -std=c++17 -O1 -fopenmp -DVEGAJET_CPU_ONLY -fno-access-control $I tests/test_$t.cpp $L -o $D/t/$t -lpthread -ldl 2>$TMPDIR/e || { grep -m3 -E "error|undefined" $TMPDIR/e; }
  (timeout 500 nice -n19 taskset -c 0-8,12-20 $D/t/$t > $D/t/$t.out 2>&1); rc=$?; [ $rc = 0 ] || bad=1; echo "test_$t rc=$rc $(tail -1 $D/t/$t.out | cut -c1-120)"; done
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; Q=$P/dsdense/work/qual6/place/S315_draft240GiB.place; B=/srv/dev-bulk/builds/ds41-iq1m-clprefill/longctx/far/p1m; W3=$P/clrace3/work
dry() { local d=$1; shift; env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 VJ_CHAT=a1,a2\;a2,b3\;a1,a2 VJ_CHAT_CHECK=state2 VJ_CHAT_STATE=2:$B VJ_SPEC_LONG_END=285 VJ_IQ_PROMPT8=0 VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=ship-row1 VJ_SPEC_OPT_M6=ship-rows \
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 \
  VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W3/mods/body_v9 VJ_SPEC_HEAD_MODS=$W3/mods/head_v12 "$@" $d/iq --no-fallback --chat "$M" "$Q" "$(realpath $D/mod)" $P/clctx/work/chat/messages.txt 200 2>&1; echo "rc=$?"; }
same() { local a b; a=$(dry $O "$@"); b=$(dry $D "$@"); [ "$a" = "$b" ] && [[ $a == *rc=0 ]] && echo "off, $*: whole output of the dry run as before (7381bece)" || { echo "off, $*: DIFFERENT"; diff <(echo "$a") <(echo "$b") | head -5 | cut -c1-300; bad=1; }; }
same VJ_IQ_DENSE_P8=1; same VJ_IQ_DENSE_P8=0
ok() { local name=$1 pat=$2; shift 2; o=$(dry $D "$@"); if [[ $o == *rc=0 ]] && grep -qE "$pat" <<<"$o"; then echo "ok $name: $(grep -E 'SPEC STACK|tile buffers|auto slots' <<<"$o" | cut -c1-420)"; else echo "WRONG $name"; tail -4 <<<"$o" | cut -c1-300; bad=1; fi; }
no() { local name=$1 pat=$2; shift 2; o=$(dry $D "$@"); if [[ $o != *rc=0 ]] && grep -q "$pat" <<<"$o"; then echo "ok refused, $name: $(grep -m1 -i refused <<<"$o" | cut -c1-230)"; else echo "WRONG $name"; tail -4 <<<"$o" | cut -c1-300; bad=1; fi; }
ok "auto 48+small, p8" "slots per card 1[34][0-9]: 48 of" VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=auto VJ_IQ_CACHE_SPLIT=48:2498560
ok "auto one size, p8" "slots per card" VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=auto
ok "auto, normal matrices" "slots per card" VJ_IQ_DENSE_P8=0 VJ_IQ_CACHE_SLOTS=auto VJ_IQ_CACHE_SPLIT=48:2498560
no "188 slots by number" "over the card limit\|does not fit\|do not fit\|refused" VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=188 VJ_IQ_CACHE_SPLIT=64:2498560
no "without the size of the draft model" "auto is for" VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=auto VJ_SPEC_DRAFT_BYTES=
no "windows check" "was not measured" VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=auto VJ_CHAT_WINDOWS=1
no "card limit 30.2" "not even" VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=auto VJ_IQ_CARD_LIMIT_GIB=30.2
rm -f $S/mock.place; [ $bad = 0 ] && echo "RESULT PASS" || echo "RESULT not passed"
