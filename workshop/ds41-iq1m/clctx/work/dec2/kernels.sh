#!/bin/bash
# kernels.sh 1m|1m2 --cpu | 1m|1m2 NAME : the decode kernels that are on by default since iq1m/merge-dec2 ALONE against the set of before, same text (VJ_SPEC_SAMETEXT=plain), one load per call.
# base = arm 41 with staging / staging; new = arm 141 = the same plus the bits that make it ship-row1 / ship-rows. No p8 matrices, no slot variable (today's 36) in both.
# No run at 12K: 951 us forecast, under the limit of 1,000 us. 1m: one place, four pairs. 1m2: second place, begins with new (a second load, only if 1m stays undecided).
# Rules, fixed on 26 Dec before any run: kernels_read.py. NOT a writing speed. The coordinator submits. Speed test with the committed proof clctx/src/proofs/kernels-1m (card.sh -p).
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; D=${BUILD:-/srv/dev-bulk/builds/ds41-iq1m-clctx/dec2b}; F=/srv/dev-bulk/builds/ds41-iq1m-clprefill/longctx/far; K=${1:?1m or 1m2}; N=${2:---cpu}
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
case $K in 1m) AT=1047744; A=41,141,141,41,41,141,141,41; X=$F/p1m; Z=$X.state; Q="1,047,000";;
 1m2) AT=1047936; A=141,41,41,141,141,41,41,141; X=$F/p1m; Z=$X.state; Q="1,047,000";; *) echo "1m or 1m2"; exit 2;; esac
[ -s $D/commit ] && [ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"
if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
cmd=(env VJ_SPEC_SAMETEXT=plain VJ_SPEC_ARMS=$A VJ_SPEC_OPT_M1=staging VJ_SPEC_OPT_M6=staging VJ_SPEC_NEW_M1=0x742000000000000 VJ_SPEC_NEW_M6=0x4762081200000000
  VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=1 VJ_SPEC_ROTATE=0 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  "VJ_SPEC_LONG=$X" "VJ_SPEC_LONG_STATE=$Z" VJ_SPEC_LONG_AT=$AT VJ_SPEC_LONG_END=${END:-280}
  VJ_SPEC_PROMPTS=prose1 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$D/mod" "$P/accept/work/prompts_c2_staging.txt" ${WORDS:-192})
cmp -s $D/commit $D/start/commit || { echo "start check belongs to another build"; exit 2; }
n=${#cmd[@]}; for ((i=0;i<n;i++)); do [ "${cmd[i]}" != "$D/iq" ] || break; done; [ $i -lt $n ]
rc=0; s=$(env -u VJ_ALLOW_GPU "${cmd[@]:1:i-1}" "$D/start/run" "$D/mod" 2>&1) || rc=$?; grep -E "START (PASS|FAIL|refused|plain|arm)|refused:|FATAL" <<<"$s" | cut -c1-200 || true; [ $rc = 0 ] || { echo "start check rc=$rc: nothing submitted"; exit 1; }
rc=0; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "DECODE SWITCHES|KERNEL FILES|SPEC (ARMS|LONG)|SAMETEXT|efused|FATAL|missing" <<<"$o" | cut -c1-200 || true; echo "dry rc=$rc"; [ $rc = 0 ] || { echo "nothing submitted"; exit 1; }
if [ "$N" = --cpu ]; then python3 -I "$P/preflight.py" "${cmd[@]}"; exit; fi
VJ_LANE=clctx VJ_BATCH=0 "$P/card.sh" -p kernels-1m -c 0,1,2 -t 300 -d "Faster parts of writing that are now switched on by default against the ones before, on the same given text behind $Q words: time saved and equal results" "$N" -- "${cmd[@]}" | tail -n 5 && rc=0 || rc=${PIPESTATUS[0]}   # card.sh writes the log to clctx/work/cards
L=$P/clctx/work/cards/$N.log; [ "$rc" = 0 ] || { echo "RUN FAILED: card.sh rc=$rc, not read as a result; log: $L"; exit "$rc"; }
[ -s "$L" ] || { echo "RUN FAILED: card.sh rc=0, but no log $L"; exit 1; }
python3 kernels_read.py $K "$L"
