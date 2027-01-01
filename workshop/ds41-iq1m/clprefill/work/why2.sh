#!/bin/bash
# why2.sh --cpu | NAME ROUTE... : why did the new draft arm choose another word at 46 behind 12,672 words of prose (prose2, JUMP)? Exactness only, no time of this run is a speed.
# One load: plain, the new arm (141) and today's arm (41) write once, as in prose2. Then, always with the same given words and every logit row up to word 60 compared:
#  1. the NEW arm's own steps (or prose2's rows, forced, if it does not choose word 22 at 46 again) with (a) today's switches, (b) all new, (c) csarows + dense p8, (d) the four expert switches;
#  2. the same words always in 1, 2, 3, 4, 5, 6 rows with today's switches: does the distance of 0.28 also come without any new kernel?
#  3. each step wholly undone, then its words one by one: does a rejected step leave anything behind?   4. today's steps like 1; one flipped lowest bit at the start; what finds no time is named.
# Reading rule, fixed on 26 Dec before the run: why2_read.py. ROUTE for card.sh by the coordinator.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; D=${BUILD:-/srv/dev-bulk/builds/ds41-iq1m-clprefill/draft3}; N=${1:---cpu}; shift || true
S=/srv/dev-bulk/vj-ds41-swarm/clrace3-state/p12k.state; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
[ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"
if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
ROWS="46:22 1/1 3/2 1/1 3/2 1/1 1/1 4/2 3/2 3/2 2/2 2/2 1/1 3/3 3/3 1/1 2/1 4/1 3/2 3/2 2/2 3/3 1/1 1/1 4/1 4/2 4/4 4/3 1/1 1/1 4/2 4/2 2/2 2/2 3/3" # the new arm in prose2, first pass
cmd=(env VJ_IQ_DENSE_P8=3 VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=0x2000df597ffa VJ_SPEC_OPT_M6=0x20005f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=1 VJ_SPEC_ROTATE=0 VJ_SPEC_CONTROL=60 VJ_SPEC_CONTROL_LAYOUT="$ROWS" VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_LONG=$W/long/p12k_on VJ_SPEC_LONG_STATE=$S VJ_SPEC_LONG_AT="12672" VJ_SPEC_LONG_END=${END:-280}
  VJ_SPEC_PROMPTS=prose1 VJ_SPEC_ARMS=141,41 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$D/mod" "$P/accept/work/prompts_c2_staging.txt" ${WORDS:-192})
if [ "$N" = --cpu ]; then env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1 | grep -E "KERNEL FILES|SPEC ARMS|efused|DERIVED|gate|FATAL|missing" | cut -c1-330; rc=${PIPESTATUS[0]}; echo "dry rc=$rc"; [ $rc = 0 ] || exit 1; python3 -I "$P/preflight.py" "${cmd[@]}"; exit; fi
[ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=clprefill VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Finds out why the new draft version wrote another word in prose: same steps with old and new kernels, compared bit for bit" "$N" -- "${cmd[@]}" | tail -n 5 || true  # rc=1 must not stop the reading rule
python3 why2_read.py "cards/$N.log"
