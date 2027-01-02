#!/bin/bash
# slots_auto.sh prose|man --cpu | prose|man NAME ROUTE... : 64 full slots per card for experts from RAM against 64 full + 124 small ones, drafted writing at 1,047,744 words, whole model, one load per text. The tool chooses 188 itself (VJ_IQ_CACHE_SLOTS=auto).
# prose: plain, 64, 188, 188, 64 on p1m (a real tail on a built state), decides. man: plain, 188, 64, 64, 188 on m1m, only must not get slower; submit it after prose is KEPT. Two runs, because one text with five passes and all its checks fills the time (slots1mb).
# Slots emptied before every pass and replay. Rules, fixed on 26 Dec before the run: slots_auto_read.py. ROUTE by the coordinator. HAVE, TRY, LIM: only for the refusal tests.
P0=/srv/dev-bulk/builds/ds41-iq1m-clprefill/longctx/far; set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; B=/srv/dev-bulk/builds/ds41-iq1m-clrace3; D=${BUILD:-$B/s7}; K=${1:?prose or man}; shift; N=${1:---cpu}; shift || true
case $K in prose) X="$P0/p1m"; S=${TRY:-64,188,188,64};; man) X="$B/far/m1m"; S=188,64,64,188;; *) echo "prose or man"; exit 2;; esac
F=/srv/dev-bulk/builds/ds41-iq1m-clprefill; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
[ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }
g=$("$F/draft4/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"
if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
cmd=(env VJ_IQ_CACHE_SLOTS=${HAVE:-auto} VJ_IQ_CACHE_SPLIT=${SPLIT:-64:2498560} VJ_SPEC_SLOTS=$S VJ_SPEC_ARMS=141,141,141,141
  VJ_IQ_DENSE_P8=3 VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=0x7022000df597ffa VJ_SPEC_OPT_M6=0x70220005f5b5ffa
  VJ_SPEC_NEW_M1=0x8060000000000000 VJ_SPEC_NEW_M6=0xc060081200000000
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=1 VJ_SPEC_ROTATE=0 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  "VJ_SPEC_LONG=$X" "VJ_SPEC_LONG_STATE=$X.state" "VJ_SPEC_LONG_AT=1047744" VJ_SPEC_LONG_END=${END:-280}
  VJ_SPEC_PROMPTS=prose1 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=${LIM:-31.5} VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$D/mod" "$P/accept/work/prompts_c2_staging.txt" 192)
cmp -s $D/commit $B/start7/commit || { echo "start check belongs to another build"; exit 2; }
n=${#cmd[@]}; for ((i=0;i<n;i++)); do [ "${cmd[i]}" != "$D/iq" ] || break; done; [ $i -lt $n ]
rc=0; s=$(env -u VJ_ALLOW_GPU "${cmd[@]:1:i-1}" "$B/start7/run" "$D/mod" 2>&1) || rc=$?; grep -E "START (PASS|FAIL|refused|plain|arm)|refused:|FATAL" <<<"$s" | cut -c1-200 || true; [ $rc = 0 ] || { echo "start check rc=$rc: nothing submitted"; exit 1; }
if [ "$N" = --cpu ]; then rc=0; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "KERNEL FILES|SPEC (ARMS|LONG)|efused|DERIVED|FATAL|missing" <<<"$o" | cut -c1-360; echo "dry rc=$rc"; [ $rc = 0 ] || exit 1; python3 -I "$P/preflight.py" "${cmd[@]}"; exit; fi
[ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
rc=0; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "efused|auto slots" <<<"$o" | cut -c1-300 || true; [ $rc = 0 ] || { echo "dry run rc=$rc: nothing submitted"; exit 1; } # with the runtime's own admission of the block
VJ_LANE=clrace3 VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Writing with the draft model near the longest context: does more room on the cards for experts from main memory make it faster, with equal results" "$N" -- "${cmd[@]}" | tail -n 5 || true  # rc=1 must not stop the reading rules
python3 slots_auto_read.py $K "cards/$N.log"
