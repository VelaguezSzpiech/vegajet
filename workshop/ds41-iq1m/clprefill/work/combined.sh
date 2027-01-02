#!/bin/bash
# combined.sh 12k|256k|1m 1|2 --cpu | 12k|256k|1m 1|2 NAME ROUTE... : everything kept so far TOGETHER against today, on the same text (VJ_SPEC_SAMETEXT=plain), whole model, one load per call.
# base = arm 41 with 36 slots (today); new = arm 141 with every kept kernel incl. dense p8, and 188 slots of two sizes. One memory plan for both (188 slots stand on the cards in every pass, the base may use 36).
# Load 1 and load 2 stand at different places of the same prose text: three pairs each, six per length. Load 1 begins with base, load 2 with new.
# Behind the passes: the own steps of both arms, each as base and as new runs, every logit row bit for bit; cards against host behind every pass; first other words and forced words with their margins.
# NOT a writing speed. Rules, fixed on 26 Dec before the run: combined_read.py. ROUTE for card.sh by the coordinator: -p combined-12k, combined-256k or combined-1m.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; D=${BUILD:-$T/draft8}; K=${1:?12k, 256k or 1m}; L=${2:?load 1 or 2}; N=${3:---cpu}; shift 2; shift || true
F=$T/longctx/far; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
case $K$L in 12k1) AT=12480;; 12k2) AT=12672;; 256k1) AT=262336;; 256k2) AT=262528;; 1m1) AT=1047744;; 1m2) AT=1047936;; *) echo "12k, 256k or 1m, load 1 or 2"; exit 2;; esac
case $K in 12k) X=$W/long/p12k_on; Z=/srv/dev-bulk/vj-ds41-swarm/clrace3-state/p12k.state; Q="12,000";; 256k) X=$F/p256k; Z=$X.state; Q="262,000";; 1m) X=$F/p1m; Z=$X.state; Q="1,047,000";; esac
case $L in 1) A=41,141,141,41,41,141; S=36,188,188,36,36,188;; 2) A=141,41,41,141,141,41; S=188,36,36,188,188,36;; esac
[ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"
if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
cmd=(env VJ_SPEC_SAMETEXT=plain VJ_IQ_CACHE_SLOTS=auto VJ_IQ_CACHE_SPLIT=64:2498560 VJ_SPEC_SLOTS=$S VJ_SPEC_ARMS=$A
  VJ_IQ_DENSE_P8=3 VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=0x7022000df597ffa VJ_SPEC_OPT_M6=0x70220005f5b5ffa
  VJ_SPEC_NEW_M1=0x8060000000000000 VJ_SPEC_NEW_M6=0xc060081200000000
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=1 VJ_SPEC_ROTATE=0 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  "VJ_SPEC_LONG=$X" "VJ_SPEC_LONG_STATE=$Z" VJ_SPEC_LONG_AT=$AT VJ_SPEC_LONG_END=${END:-280}
  VJ_SPEC_PROMPTS=prose1 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$D/mod" "$P/accept/work/prompts_c2_staging.txt" ${WORDS:-192})
cmp -s $D/commit $D/start/commit || { echo "start check belongs to another build: build8.sh"; exit 2; }
n=${#cmd[@]}; for ((i=0;i<n;i++)); do [ "${cmd[i]}" != "$D/iq" ] || break; done; [ $i -lt $n ]
rc=0; s=$(env -u VJ_ALLOW_GPU "${cmd[@]:1:i-1}" "$D/start/run" "$D/mod" 2>&1) || rc=$?; grep -E "START (PASS|FAIL|refused|plain|arm)|refused:|FATAL" <<<"$s" | cut -c1-200 || true; [ $rc = 0 ] || { echo "start check rc=$rc: nothing submitted"; exit 1; }
rc=0; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "KERNEL FILES|SPEC (ARMS|LONG)|SAMETEXT|efused|auto slots|two sizes|index_split|FATAL|missing" <<<"$o" | cut -c1-300 || true; echo "dry rc=$rc"; [ $rc = 0 ] || { echo "nothing submitted"; exit 1; } # with the runtime's own admission of the block
if [ "$N" = --cpu ]; then python3 -I "$P/preflight.py" "${cmd[@]}"; exit; fi
[ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=clprefill VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "All finished faster parts of writing with the draft model together against today, on the same given text behind $Q words: time saved and equal results" "$N" -- "${cmd[@]}" | tail -n 5 || true  # rc=1 must not stop the reading rules
python3 combined_read.py $K "cards/$N.log"
