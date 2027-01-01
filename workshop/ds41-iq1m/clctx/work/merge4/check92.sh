#!/bin/bash
# check.sh : iq1m/clctx-merge4 (6c19ce35, 32d6f026, c1ce0d9b, 078823f1 on 746a6dad) on the CPU: tests of both sides, whole dry runs of the real program with and without the switch. Waits while a card job runs.
[ -n "${FREE_BY:-}" ] || FREE_BY=1 exec python3 -I -B /srv/dev/projects/ds41-iq1m/clctx/work/free.py bash "$0" "$@" # stands still for the whole length of a card run
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$T/merge4; D=$T/merge4e; F=$T/merge4f; O=$T/chatsavef3; P=/srv/dev/projects/ds41-iq1m; export TMPDIR=/dev/shm/clctx; mkdir -p $TMPDIR $D/t; cd $S; bad=0
quiet() { while gpuq status 2>/dev/null | grep -q '"purpose"'; do sleep 10; done; }
I="-I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm"; L=$(ls $D/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill'); echo "commit $(cat $D/commit)"
for t in ram_engine ram_two_sizes spec_stack spec_room chat_run chat_save spec_pass chat_layout spec_long host_cpus fixed_steps step_trace; do [ -f tests/test_$t.cpp ] || { echo "test_$t: no such file"; continue; }
  quiet; nice -n19 taskset -c 0-8,12-20 g++ -std=c++17 -O1 -fopenmp -DVEGAJET_CPU_ONLY -fno-access-control $I tests/test_$t.cpp $L -o $D/t/$t -lpthread -ldl 2>$TMPDIR/e || { grep -m3 -E "error|undefined" $TMPDIR/e; }
  (timeout --foreground 7200 nice -n19 taskset -c 0-8,12-20 $D/t/$t > $D/t/$t.out 2>&1); rc=$?; [ $rc = 0 ] || bad=1; echo "test_$t rc=$rc $(tail -1 $D/t/$t.out | cut -c1-120)"; done
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; Q=$P/dsdense/work/qual6/place/S315_draft240GiB.place; B=/srv/dev-bulk/builds/ds41-iq1m-clprefill/longctx/far/p1m; W3=$P/clrace3/work
dry() { local d=$1; shift; env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 VJ_CHAT=a1,a2\;a2,b3\;a1,a2 VJ_CHAT_CHECK=state2 VJ_CHAT_STATE=2:$B VJ_SPEC_LONG_END=285 VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=ship-row1 VJ_SPEC_OPT_M6=ship-rows \
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 \
  VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W3/mods/body_v9 VJ_SPEC_HEAD_MODS=$W3/mods/head_v12 "$@" $d/iq --no-fallback --chat "$M" "$Q" "$(realpath $O/mod)" $P/clctx/work/chat/messages.txt 200 2>&1; echo "rc=$?"; }
same() { local a b; quiet; a=$(dry $O "$@"); b=$(dry $D VJ_SPEC_STACK=off "$@"); c=$(grep -c "^SPEC STACK .*VJ_SPEC_STACK=off" <<<"$b"); b=$(grep -v "^SPEC STACK" <<<"$b"); [ "$a" = "$b" ] && [ "$c" = 1 ] && [[ $a == *rc=0 ]] && echo "off, $*: whole output of the dry run as before (7381bece), plus the line SPEC STACK" || { echo "off, $*: DIFFERENT"; diff <(echo "$a") <(echo "$b") | head -5 | cut -c1-300; bad=1; }; }
same VJ_IQ_DENSE_P8=1; same VJ_IQ_DENSE_P8=0; same VJ_IQ_DENSE_P8=
named() { local w=$1 m=$2 s=$3 a b; shift 3; quiet; a=$(dry $F "$@" VJ_IQ_CACHE_SLOTS=auto VJ_IQ_CACHE_SPLIT=$s); b=$(dry $D "$@" | sed "/^SPEC STACK/s/(default, two sizes default)/(named, two sizes named)/"); [ "$a" = "$b" ] && [[ $a == *rc=0 ]] && echo "$w: whole output as merge4f with $s named (only the words default/named differ)" || { echo "$w: DIFFERENT"; diff <(echo "$a") <(echo "$b") | head -5 | cut -c1-300; bad=1; }; }
named "nothing named" x 36:2498560; named "p8 named" x 48:2498560 VJ_IQ_DENSE_P8=1; named "normal matrices named" x 36:2498560 VJ_IQ_DENSE_P8=0
ok() { local name=$1 pat=$2; shift 2; o=$(dry $D "$@"); if [[ $o == *rc=0 ]] && grep -qE "$pat" <<<"$o"; then echo "ok $name: $(grep -E 'SPEC STACK|tile buffers|auto slots' <<<"$o" | cut -c1-420)"; else echo "WRONG $name"; tail -4 <<<"$o" | cut -c1-300; bad=1; fi; }
no() { local name=$1 pat=$2; shift 2; o=$(dry $D "$@"); if [[ $o != *rc=0 ]] && grep -q "$pat" <<<"$o"; then echo "ok refused, $name: $(grep -m1 -i refused <<<"$o" | cut -c1-230)"; else echo "WRONG $name"; tail -4 <<<"$o" | cut -c1-300; bad=1; fi; }
ok "auto 48+small, p8" "slots per card 1[34][0-9]: 48 of" VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=auto VJ_IQ_CACHE_SPLIT=48:2498560
ok "auto one size, p8" "slots per card" VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=auto
ok "auto, 48 full, normal matrices" "slots per card 82" VJ_IQ_DENSE_P8=0 VJ_IQ_CACHE_SLOTS=auto VJ_IQ_CACHE_SPLIT=48:2498560
no "140 slots by number beside the 8-bit reading" "refused" VJ_IQ_CACHE_SLOTS=140 VJ_IQ_CACHE_SPLIT=48:2498560
ok "default" "slots per card 92: 36 of 4546560 bytes and 56 of 2498560 bytes \(card 1: full ones\) \(default, two sizes default\); dense matrices normal \(not set\)"
ok "p8 named" "slots per card 140: 48 of .*\(default, two sizes default\); dense matrices p8 \(named\)" VJ_IQ_DENSE_P8=1
ok "36 named" "slots per card 36: .*\(named\); dense matrices normal \(not set, VJ_IQ_CACHE_SLOTS is named\)" VJ_IQ_CACHE_SLOTS=36
ok "normal matrices named" "slots per card 92: .*normal \(named\)" VJ_IQ_DENSE_P8=0
ok "8-bit reading named" "slots per card 92: .*normal \(not set\)" VJ_IQ_PROMPT8=1
no "both forms in turn, as before" "one form of the matrices" VJ_IQ_DENSE_P8=3
no "a p8 copy beside, as before (merge4f, 7381bece)" "does not fit beside the experts" VJ_IQ_DENSE_P8=2
ok "windows check, nothing named" "slots per card 36: .*was not measured" VJ_CHAT_WINDOWS=1
ok "size of the draft model not named" "slots per card 36: .*auto needs it" VJ_SPEC_DRAFT_BYTES=
no "misspelled VJ_SPEC_STACK" "is unknown" VJ_SPEC_STACK=36
no "188 slots by number" "over the card limit\|does not fit\|do not fit\|refused" VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=188 VJ_IQ_CACHE_SPLIT=64:2498560
no "without the size of the draft model" "auto is for" VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=auto VJ_SPEC_DRAFT_BYTES=
no "windows check" "was not measured" VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=auto VJ_CHAT_WINDOWS=1
no "card limit 30.2" "not even" VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=auto VJ_IQ_CARD_LIMIT_GIB=30.2
rm -f $S/mock.place; [ $bad = 0 ] && echo "RESULT PASS" || echo "RESULT not passed"
