#!/bin/bash
# Ready-to-run same-load A/B card run for dspark-body-u4-hc + ar_post Jacobi fix + dspark-attn-split.
# Run directly when gpuq opens: bash /srv/dev/projects/ds41-iq1m/dspark/work/run_body_v8_ab.sh [name]
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m
W=$P/dspark/work
n=${1:-body-v8-ab1}
PROMPTS=${VJ_SPEC_PROMPTS:-prose1,prose2}
ARMS=${VJ_SPEC_ARMS:-30,5}
N=${N:-48}
VJ_LANE=dspark VJ_BATCH=0 "$P/card.sh" \
  -d "A/B verifies ar_post Jacobi fix, dspark-attn-split, and dspark-body-u4-hc draft+commit speedup and prose acceptance" \
  -p dspark-body-u4-hc \
  -c 0,1,2 -t 300 "$n" -- \
  env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=1 \
  VJ_FLOW_OPT=0x5f5b5ffe \
  VJ_SPEC_OPT_M1=0x1f597ffe \
  VJ_SPEC_OPT_M6=0x5f5b5ffe \
  VJ_SPEC_DRAFT=dspark \
  VJ_DSPARK_COMMIT_TRACE=1 \
  VJ_SPEC_PROMPTS="$PROMPTS" \
  VJ_SPEC_ARMS="$ARMS" \
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 \
  VJ_SPEC_HASH="$P/dspark/src/tests/data/engram_hash_tables.bin" \
  VJ_IQ_CARD_LIMIT_GIB=31.5 \
  VJ_SPEC_DRAFT_BYTES=2480000000 \
  VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 \
  VJ_SPEC_BIAS="$P/dshead/work/tables" \
  VJ_SPEC_BODY_MODS="$W/mods/body_v8" \
  VJ_SPEC_HEAD_MODS="$W/mods/head_accept" \
  "$W/port_b/iq" --no-fallback --spec \
  /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
  "$P/dsdense/work/qual6/place/S315_draft240GiB.place" \
  "$W/mods/base_v8" \
  "$W/all_prompts.txt" "$N"
