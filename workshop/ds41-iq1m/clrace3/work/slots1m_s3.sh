#!/bin/bash
# slots1m.sh --cpu | NAME ROUTE... : 36 against 64 slots per card for experts from RAM, drafted writing at 1,047,744 words, whole model, one load. All new kernels in every draft arm; 64 slots in card memory in every arm.
# plain (36), 36, 64, 64, 36 on p1m (a real tail on a built state; tail p12k, prose), then the steps of both arms with 36 and with 64 slots bit for bit; slots emptied before every pass and replay. Behind that, only if everything of p1m is done and time is
# left: m1m (tail = man pages with their real continuation), plain, 64, 36: reported, not judged. At the end the card memory really in use. Rules, fixed on 26 Dec before the run: slots1m_read.py. ROUTE by the coordinator.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; B=/srv/dev-bulk/builds/ds41-iq1m-clrace3; D=${BUILD:-$B/s2}; N=${1:---cpu}; shift || true
F=/srv/dev-bulk/builds/ds41-iq1m-clprefill; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
[ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }
g=$("$F/draft4/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"
if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
cmd=(env VJ_IQ_CACHE_SLOTS=${HAVE:-64} VJ_SPEC_SLOTS=36,64,64,36 VJ_SPEC_LAST_SLOTS=64,36 VJ_SPEC_ARMS=141,141,141,141 VJ_SPEC_LAST_ARMS=141,141
  VJ_IQ_DENSE_P8=3 VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=0x7022000df597ffa VJ_SPEC_OPT_M6=0x70220005f5b5ffa
  VJ_SPEC_NEW_M1=0x8060000000000000 VJ_SPEC_NEW_M6=0xc060081200000000
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=1 VJ_SPEC_ROTATE=0 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  "VJ_SPEC_LONG=$F/longctx/far/p1m;$B/far/m1m" "VJ_SPEC_LONG_STATE=$F/longctx/far/p1m.state;$B/far/m1m.state" "VJ_SPEC_LONG_AT=1047744;1047744" VJ_SPEC_LONG_END=${END:-280}
  VJ_SPEC_PROMPTS=prose1 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$D/mod" "$P/accept/work/prompts_c2_staging.txt" 192)
cmp -s $D/commit $B/start3/commit || { echo "start check belongs to another build"; exit 2; }
n=${#cmd[@]}; for ((i=0;i<n;i++)); do [ "${cmd[i]}" != "$D/iq" ] || break; done; [ $i -lt $n ]
rc=0; s=$(env -u VJ_ALLOW_GPU "${cmd[@]:1:i-1}" "$B/start3/run" "$D/mod" 2>&1) || rc=$?; grep -E "START (PASS|FAIL|refused|plain|arm)|refused:|FATAL" <<<"$s" | cut -c1-200 || true; [ $rc = 0 ] || { echo "start check rc=$rc: nothing submitted"; exit 1; }
if [ "$N" = --cpu ]; then rc=0; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "KERNEL FILES|SPEC (ARMS|LONG)|efused|DERIVED|FATAL|missing" <<<"$o" | cut -c1-360; echo "dry rc=$rc"; [ $rc = 0 ] || exit 1; python3 -I "$P/preflight.py" "${cmd[@]}"; exit; fi
[ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=clrace3 VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Writing with the draft model near the longest context: does more room on the cards for experts from main memory make it faster, with equal results" "$N" -- "${cmd[@]}" | tail -n 5 || true  # rc=1 must not stop the reading rules
python3 slots1m_read.py "cards/$N.log"
