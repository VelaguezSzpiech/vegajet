#!/bin/bash
# Coordinator 10:27 cool single-load diagnostic + route capture:
#   1. Exact top-2 logit values (id1, v1, id2, v2, margin) on code1 (plain + 1 arm: 18, ~2.5s GPU)
#      with VJ_SPEC_FULL_LOGITS=1 to inspect token 54 divergence for Coordinator & clprose.
#   2. Full 33 held-out text route capture (place30/in/*.in -> place30/out1/{all.trace,segments,counts}, ~26s GPU)
#      Total GPU work ~29s -> stays well below 82 C thermal limit.
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m
W=$P/accept/work
NAME="${1:-margin_code1_cap33}"
PROMPTS="${VJ_SPEC_PROMPTS:-code1}"
ARMS="${VJ_SPEC_ARMS:-18}"
N="${N:-96}"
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
  VJ_SPEC_STEP_LOG=0
  VJ_SPEC_FULL_LOGITS=1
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
rm -rf "$W/place30/out1"
until awk '/MemAvailable/{exit !($2 >= 40*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=accept VJ_BATCH=0 "$P/card.sh" \
  -d "Captures exact top-2 logit margins at code1 token 54 and records routes for 33 held-out texts in one cool load" \
  -m "exact: top-2 logit margin values at code1 diff plus 33 held-out text route capture after 82C stop" \
  -c 0,1,2 -t 300 "$NAME" -- "${CMD[@]}" 2>&1 | tail -n 150
