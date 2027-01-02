#!/bin/bash
# draft256.sh --cpu | NAME ROUTE... : drafted writing at 262,336 words, whole model, one load. First, for bits only, a short place at 12,672 (plain, new, today; own steps of both arms; nothing starts there after 150 s),
# then 262,336: plain, today, new, new, today, then both arms' own steps with both sets of switches, cards against host behind every pass, first other words with margin and distance.
# today = arm 41 with the older long-context switches (idxbatch unionorder idxsplit20 idxsplitlow longchain); new = the same + dense p8, csarows and idxscan (with the cut selection) in all passes, the four expert switches at 2 to 6 rows.
# State p256k: the front n20k repeated, the tail p12k with its real continuation, rotated parts turned to their new place (tools/iq_far_state). Speed and equal bits, nothing about the quality of text at that length.
# Reading rules, fixed on 26 Dec before the run: draft256_read.py; forecast longctx/forecast256.py. ROUTE for card.sh by the coordinator.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; D=${BUILD:-$T/draft5}; N=${1:---cpu}; shift || true
F=$T/longctx/far; Z=/srv/dev-bulk/vj-ds41-swarm/clrace3-state/p12k.state; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
[ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"
if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
if [ "${SHORT:-1}" = 1 ]; then TEXT="$W/long/p12k_on;$F/p256k"; STATE="$Z;$F/p256k.state"; AT="12672;262336"; END=${END:-150,280}; FIRST=141,41; else TEXT=$F/p256k; STATE=$F/p256k.state; AT=262336; END=${END:-280}; FIRST=; fi
cmd=(env VJ_IQ_DENSE_P8=3 VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=${START_OPT:-0x20005f5b5ffa} VJ_SPEC_OPT_M1=0x7022000df597ffa VJ_SPEC_OPT_M6=0x70220005f5b5ffa
  VJ_SPEC_NEW_M1=0x8060000000000000 VJ_SPEC_NEW_M6=0xc060081200000000
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=1 VJ_SPEC_ROTATE=0 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_LONG="$TEXT" VJ_SPEC_LONG_STATE="$STATE" VJ_SPEC_LONG_AT="$AT" VJ_SPEC_LONG_END=$END VJ_SPEC_FIRST_ARMS=$FIRST
  VJ_SPEC_PROMPTS=prose1 VJ_SPEC_ARMS=41,141,141,41 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$D/mod" "$P/accept/work/prompts_c2_staging.txt" ${WORDS:-192})
# The start in its real order on the CPU (tests/test_spec_start.cpp: real backend, real module files): VJ_FLOW_OPT holds only what is loaded at that point; the index split comes after it, for the switches of the arms.
cmp -s $D/commit $T/start/commit || { echo "start check belongs to another build: build_start.sh $D"; exit 2; }
n=${#cmd[@]}; e=("${cmd[@]}"); for ((i=0;i<n;i++)); do [ "${e[i]}" != "$D/iq" ] || break; done; [ $i -lt $n ]
rc=0; s=$(env -u VJ_ALLOW_GPU "${e[@]:1:i-1}" "$T/start/run" "$D/mod" 2>&1) || rc=$?; grep -E "START (PASS|FAIL|refused|plain|arm|switches)|refused:|INDEX SPLIT|index split|FATAL|RECORDER" <<<"$s" | cut -c1-200; [ $rc = 0 ] || { echo "start check rc=$rc: nothing submitted"; exit 1; }
if [ "$N" = --cpu ]; then env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1 | grep -E "KERNEL FILES|SPEC (ARMS|LONG)|efused|DERIVED|index_split|gate|FATAL|missing" | cut -c1-330; rc=${PIPESTATUS[0]}; echo "dry rc=$rc"; [ $rc = 0 ] || exit 1; python3 -I "$P/preflight.py" "${cmd[@]}"; exit; fi
[ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=clprefill VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Writing with the draft model behind 262,000 words: all finished faster kernels against today, speed and equal bits, first a short check behind 12,672 words" "$N" -- "${cmd[@]}" | tail -n 5 || true  # rc=1 must not stop the reading rules
python3 draft256_read.py "cards/$N.log"
