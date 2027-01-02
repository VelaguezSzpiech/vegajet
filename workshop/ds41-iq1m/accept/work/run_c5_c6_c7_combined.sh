#!/bin/bash
# ONE-LOAD combined run (Coordinator 09:40 + Cycles 5, 6, 7):
#   1. Cycle 5 balanced placement (S315_draft240GiB_bal_w05.place)
#   2. Cycle 6 O3 Full Ordered Overlap (accept-ordered-overlap, arm 23 ovl=0 vs arm 21 ovl=1)
#   3. Cycle 7 Layer-1 Engram Scale Pinning (accept-engram-pin-scales, arm 21/22 pin=0 vs arm 18/19 pin=1)
#      on prose_p512, prose2, code1 (N=96) on staging c0eaeaf9 (downrows bit 30, mods/m13_staging).
#   4. Post-spec 33 held-out text route capture (place30/in/*.in -> place30/out1/{all.trace,segments,counts})
#      in the EXACT SAME MODEL LOAD (saves 72s model reload).
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m
W=$P/accept/work
NAME="${1:-c5_c6_c7_combined_cap33}"
PROMPTS="${VJ_SPEC_PROMPTS:-prose_p512,prose2,code1}"
ARMS="${VJ_SPEC_ARMS:-23,21,18,22,19}"
N="${N:-96}"
PROOF="${VJ_SPEC_PROOF:-accept-engram-pin-scales}"
PLACE="${PLACE:-$W/S315_draft240GiB_bal_w05.place}"
MODS="${MODS:-$W/mods/m13_staging}"
DOCS="$(cat "$W/place30/docs.txt")"

CMD=(env
  VJ_IQ_VERIFY_FLOW=1
  VJ_CODE_BOTH=1
  VJ_FLOW_KA_VRAM=pool
  VJ_IQ_PLANAR=0
  VJ_IQ_PLANAR_Q1=0
  VJ_FLOW_OPT=0x5f5b5ffa
  VJ_SPEC_OPT_M1=0x1f597ffa
  VJ_SPEC_OPT_M6=0x5f5b5ffa
  VJ_ENGRAM_IO_URING=1
  VJ_ENGRAM_PIN_SCALES=1
  VJ_SPEC_STEP_LOG=1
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
  VJ_SPEC_CAPTURE_DIR="$W/place30/in"
  VJ_SPEC_CAPTURE_OUT="$W/place30/out1"
  VJ_SPEC_CAPTURE_DOCS="$DOCS"
  "$W/b/c7/iq" --no-fallback --spec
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
    VJ_SPEC_CAPTURE_DIR="$W/place30/in" \
    VJ_SPEC_CAPTURE_OUT="$W/place30/out1" \
    VJ_SPEC_CAPTURE_DOCS="$DOCS" \
    "$W/b/c7/iq" --no-fallback --dry \
    /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
    "$PLACE" \
    "$MODS" \
    "$P/main/work/t26/in26/test-prose.in" "$N"
  exit 0
fi
rm -rf "$W/place30/out1"
until awk '/MemAvailable/{exit !($2 >= 40*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=accept VJ_BATCH=0 "$P/card.sh" \
  -d "Tests balanced placement, O3 ordered overlap, and Layer-1 Engram scale pinning in one load, then captures routes for 33 held-out texts" \
  -p "$PROOF" \
  -c 0,1,2 -t 300 "$NAME" -- "${CMD[@]}" 2>&1 | tail -n 150
