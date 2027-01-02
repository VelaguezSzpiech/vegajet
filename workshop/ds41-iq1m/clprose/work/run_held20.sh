#!/bin/bash
# run_held20.sh PART   PART 1 or 2: ten held-out natural texts each (prompts_held20.txt, 64 tokens in, 64 out), plain and arms 19 (today's best rule) and 25 (the same with
# VJ_IQ_M25_FAST). Texts were captured for the placement study of accept, never used to choose a draft rule. Split because c8_m25_ab_m14
# reached 82 C with 6 long passes. DRY=1: preflight only. SPEED run: clprose is cleared for exactness only, so the coordinator or accept decides who starts it.
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m; W=$P/clprose/work; PART=${1:?part 1 or 2}; NAME=held20_$PART; N=64; ARMS=19,25
IQ=${IQ:-$P/clmega/work/b/st2/iq}; MODS=${MODS:-$P/clmega/work/mod/m15}; PLACE=$P/dsdense/work/qual6/place/S315_draft240GiB.place
PROMPTS=$(awk -v p="$PART" '(p==1)==(NR<=10){printf "%s%s",(c++?",":""),$1}' "$W/prompts_held20.txt")
CMD=(env
  VJ_IQ_VERIFY_FLOW=1
  VJ_CODE_BOTH=1
  VJ_FLOW_KA_VRAM=pool
  VJ_IQ_PLANAR=0
  VJ_IQ_PLANAR_Q1=0
  VJ_FLOW_OPT=0x5f5b5ffa
  VJ_SPEC_OPT_M1=0xdf597ffa
  VJ_SPEC_OPT_M6=0x5f5b5ffa
  VJ_ENGRAM_IO_URING=1
  VJ_ENGRAM_PIN_SCALES=1
  VJ_SPEC_STEP_LOG=0
  VJ_SPEC_FULL_LOGITS=0
  VJ_SPEC_REPORT_DIFF=1
  VJ_SPEC_DRAFT=dspark
  VJ_SPEC_PROMPTS="$PROMPTS"
  VJ_SPEC_ARMS="$ARMS"
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214
  VJ_SPEC_HASH="$P/cldraft/src/tests/data/engram_hash_tables.bin"
  VJ_IQ_CARD_LIMIT_GIB=31.5
  VJ_SPEC_DRAFT_BYTES=2480000000
  VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3
  VJ_SPEC_BIAS="$P/dshead/work/tables"
  VJ_SPEC_BODY_MODS="$P/dspark/work/mods/body"
  VJ_SPEC_HEAD_MODS="$P/accept/work/mods/head"
  "$IQ" --no-fallback --spec
  /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
  "$PLACE"
  "$MODS"
  "$W/prompts_held20.txt" "$N"
)

python3 -I "$P/preflight.py" "${CMD[@]}"
if [[ "${DRY:-0}" == "1" ]]; then
  env \
    VJ_IQ_CARD_LIMIT_GIB=31.5 \
    VJ_SPEC_DRAFT_BYTES=2480000000 \
    VJ_ENGRAM_IO_URING=1 \
    VJ_ENGRAM_PIN_SCALES=1 \
    "$IQ" --no-fallback --dry \
    /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
    "$PLACE" \
    "$MODS" \
    "$P/main/work/t26/in26/test-prose.in" "$N"
  exit 0
fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=${VJ_LANE:?name the lane that is cleared for a speed run} VJ_BATCH=0 "$P/card.sh" -d "Measures writing with drafts on ten new prose texts that were never used for choosing, in one load, part $PART of 2" \
  -p accept-m25-routed-dispatch -c 0,1,2 -t 300 "$NAME" -- "${CMD[@]}" 2>&1 | tail -n 150
