#!/bin/bash
# score.sh short|1m old-new|stack --cpu | ... NAME ROUTE... : LEVELS on real prose for the scoreboard (user order of 26 Dec 11:17). No before/after claim, no verdict; read by scoreboard.py only.
# old-new: staging's default of today and the new default (ship-row1 / ship-rows), 36 slots, in one load. stack: new default + p8 matrices + 188 slots, a load of its own, as it would ship (VJ_IQ_DENSE_P8=1).
# Every version: plain and drafted, the draft model writes FREELY. Arms: plain (always first, the version of the base), 46 plain again, 41 drafts, 1xx the same with the new default.
# short: three novels, 1,200 words each, read once with rests (VJ_SPEC_PACED). 1m: REAL TAIL ON A BUILT STATE: 12,288 real prose words behind a real 20,480-word text repeated 51 times; two places of that one tail.
# stack sets no decode switch: the defaults of the build are ship-row1 / ship-rows, and stored p8 matrices need none (the build refuses the switch densep8 there).
# FAR=.../pn1m: the same places with a NOVEL as the tail (novel/novel.sh). The table names the tail.
# TEXTS=p-immensee: only this text (repeat after scoresh_on / scoresh_stack ran out of time there).
# VJ_SPEC_TIE_CHECK=0: where drafts choose another word than plain is printed, the margin is not. ROUTE for card.sh by the coordinator.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; D=${BUILD:-$T/draft9}; K=${1:?short or 1m}; V=${2:?old-new or stack}; N=${3:---cpu}; shift 2; shift || true
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; F=${FAR:-$T/longctx/far/p1m}
case $V in
 old-new) S=(VJ_SPEC_OPT_M1=staging VJ_SPEC_OPT_M6=staging VJ_SPEC_NEW_M1=0x742000000000000 VJ_SPEC_NEW_M6=0x4762081200000000); A=146,141,41,141,146;;
 stack) S=(VJ_IQ_DENSE_P8=1 VJ_IQ_CACHE_SLOTS=auto VJ_IQ_CACHE_SPLIT=64:2498560); A=41,41,46,41;;
 *) echo "old-new or stack"; exit 2;; esac
case $K in short) L=(VJ_SPEC_PACED=1 VJ_SPEC_PROMPTS=${TEXTS:-p-trial,p-anne,p-immensee}); X=$PWD/score_short.txt; Q="1,200 words of a novel, ${TEXTS:-three texts}";;
 1m) L=(VJ_SPEC_LONG=$F VJ_SPEC_LONG_STATE=$F.state VJ_SPEC_LONG_AT=1047744,1047936 VJ_SPEC_PROMPTS=prose1); X=$P/accept/work/prompts_c2_staging.txt; Q="1,047,000 words (a real tail on a built state)";; *) echo "short or 1m"; exit 2;; esac
[ -s $D/commit ] && [ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"
if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
cmd=(env "${S[@]}" "${L[@]}" VJ_SPEC_ARMS=${ARMS:-$A} VJ_SPEC_LONG_END=${END:-280}
  VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=0 VJ_SPEC_ROTATE=0 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$(realpath $D/mod)" "$X" ${WORDS:-192})
case $V in stack) grep -aq 'SPEC MATRICES' "$D/iq" || { echo "this build does not log the p8 matrices: scoreboard.py could not name the version"; exit 2; };; esac
cmp -s $D/commit $D/start/commit || { echo "start check belongs to another build"; exit 2; }
n=${#cmd[@]}; for ((i=0;i<n;i++)); do [ "${cmd[i]}" != "$D/iq" ] || break; done; [ $i -lt $n ]
rc=0; s=$(env -u VJ_ALLOW_GPU "${cmd[@]:1:i-1}" "$D/start/run" "$D/mod" 2>&1) || rc=$?; grep -E "START (PASS|FAIL|refused|plain|arm)|refused:|FATAL" <<<"$s" | cut -c1-200 || true; [ $rc = 0 ] || { echo "start check rc=$rc: nothing submitted"; exit 1; }
rc=0; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "DECODE SWITCHES|KERNEL FILES|SPEC (ARMS|LONG|PACED)|efused|auto slots|two sizes|FATAL|missing" <<<"$o" | cut -c1-260 || true; echo "dry rc=$rc"; [ $rc = 0 ] || { echo "nothing submitted"; exit 1; }
if [ "$K" = short ] && ! grep -q "SPEC PACED text" <<<"$o"; then echo "this build does not know VJ_SPEC_PACED: 1,200 words without rests would reach the heat stop. Nothing submitted"; exit 1; fi
if [ "$N" = --cpu ]; then python3 -I "$P/preflight.py" "${cmd[@]}"; exit; fi
[ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=${VJ_LANE:-clprefill} VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "How fast the model writes real prose after $Q, with and without the draft model, for the table of speeds. No comparison is claimed" "$N" -- "${cmd[@]}" | tail -n 5 || true
python3 scoreboard.py "$P/${VJ_LANE:-clprefill}/work/cards/$N.log"
