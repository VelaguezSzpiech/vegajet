#!/bin/bash
# run_survey4.sh [NAME]   One row against six from the same state at every token. Setup of accept c3_engram_p2c1_m12 (same placement, code objects, masks: both cases at token 54 were there), arms 5 and 0,
# two short prompts, untimed replays with all logits after each differing arm. DRY=1: preflight only.
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m; W=$P/clprose/work; A=$P/accept/work; NAME=${1:-survey4}
CMD=(env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
  VJ_FLOW_OPT=0x1f5b5ffa VJ_SPEC_OPT_M1=0x1f597ffa VJ_SPEC_OPT_M6=0x1f5b5ffa VJ_ENGRAM_IO_URING=1
  VJ_IQ_EXACT=1 VJ_SPEC_FULL_LOGITS=1 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_SURVEY="$W/survey/s4" VJ_SPEC_SURVEY_CONTROL=1 VJ_SPEC_DRAFT=dspark VJ_SPEC_PROMPTS=code1,prose2,prose1full VJ_SPEC_ARMS=5,0
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH="$P/cldraft/src/tests/data/engram_hash_tables.bin"
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS="$P/dshead/work/tables"
  VJ_SPEC_BODY_MODS="$P/dspark/work/mods/body" VJ_SPEC_HEAD_MODS="$A/mods/head"
  "$W/b/survey4/iq" --no-fallback --spec /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
  "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$A/mods/m13_staging" "$A/prompts_c2_staging.txt" 96)
python3 -I "$P/preflight.py" "${CMD[@]}"
python3 -I "$W/modcheck.py" "$A/cards/c5_c6_c7_combined_cap33.log" "$W/b/survey4/iq" "$A/mods/m13_staging" "$P/dspark/work/mods/body" "$A/mods/head" | cut -c1-200
if [[ ${DRY:-0} == 1 ]]; then exec env VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 "$W/b/survey4/iq" --no-fallback --dry /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$A/mods/m13_staging" "$P/main/work/t26/in26/test-prose.in" 96; fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=clprose VJ_BATCH=0 "$P/card.sh" -d "Compares single-token steps with six-token steps from the same state at every token and repeats each with the stored codes of the other,to see whether rounding alone explains the gap" \
  -m 'exact: one row against six rows from the same state at every token, no speed claim' -c 0,1,2 -t 300 "$NAME" -- "${CMD[@]}" 2>&1 | tail -n 60
