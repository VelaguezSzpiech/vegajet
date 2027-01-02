#!/bin/bash
# Cycle 8 cool one-load A/B for accept-m25-routed-dispatch (VJ_IQ_M25_FAST=1):
#   - Base: overnight/staging b7affe7f (mega14: M1=0xdf597ffa, M6=0x5f5b5ffa, clmega/work/mod/m14)
#   - Placement: S315_draft240GiB.place (proven best on 33 held-out texts)
#   - Prompts: code1, prose_p512 (N=96), Arms: 28,29 (depth-4 M5 m25=0 vs 1), 19,25 (V3-skip m25=0 vs 1)
#   - Only 10 passes (~28s GPU work) -> stays well below 82 C thermal limit.
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m
W=$P/accept/work
NAME="${1:-c8_m25_ab_m14}"
PROMPTS="${VJ_SPEC_PROMPTS:-code1,prose_p512}"
ARMS="${VJ_SPEC_ARMS:-28,29,19,25}"
N="${N:-96}"
PROOF="${VJ_SPEC_PROOF:-accept-m25-routed-dispatch}"
PLACE="${PLACE:-$P/dsdense/work/qual6/place/S315_draft240GiB.place}"
MODS="${MODS:-$P/clmega/work/mod/m14}"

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
  "$W/b/c8/iq" --no-fallback --spec
  /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
  "$PLACE"
  "$MODS"
  "$W/prompts_c2_staging.txt" "$N"
)

python3 -I "$P/preflight.py" "${CMD[@]}"
if [[ "${DRY:-0}" == "1" ]]; then
  env \
    VJ_IQ_CARD_LIMIT_GIB=31.5 \
    VJ_SPEC_DRAFT_BYTES=2480000000 \
    VJ_ENGRAM_IO_URING=1 \
    VJ_ENGRAM_PIN_SCALES=1 \
    "$W/b/c8/iq" --no-fallback --dry \
    /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
    "$PLACE" \
    "$MODS" \
    "$P/main/work/t26/in26/test-prose.in" "$N"
  exit 0
fi
until awk '/MemAvailable/{exit !($2 >= 40*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=accept VJ_BATCH=0 "$P/card.sh" \
  -d "Tests unlocking flat, live-grid, paired, and row-wise down dispatch on intermediate 2 to 5 row verify steps in one cool load" \
  -p "$PROOF" \
  -c 0,1,2 -t 300 "$NAME" -- "${CMD[@]}" 2>&1 | tail -n 150
