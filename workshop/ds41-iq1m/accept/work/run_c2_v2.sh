#!/bin/bash
# Split 2-prompt Cycle 2 V3 card run on mega6/mega8 (UPDATE 119.4: <=2 prompts per run to stay <75 C).
# Usage: ./run_c2_v2.sh [RUN_NAME]  (override VJ_SPEC_PROMPTS=prose1,prose2 or prose3,code1, VJ_SPEC_FULL_LOGITS=1)
set -euo pipefail
NAME="${1:-rr_skip_v3_p12}"
PROMPTS="${VJ_SPEC_PROMPTS:-prose1,prose2}"
ARMS="${VJ_SPEC_ARMS:-5,0,11,12}"
N="${N:-96}"
FULL_LOGITS="${VJ_SPEC_FULL_LOGITS:-1}"

VJ_LANE=accept VJ_BATCH=0 /srv/dev/projects/ds41-iq1m/card.sh \
  -d "Measure Cycle 2 V3 (spike-immune warm-scale + online bias_shift + 3-pt lag-aware GH skip) against D5 and shipped adaptive on two prompts (<75 C) with top-2 margins" \
  -p accept-predraft-skip \
  -c 0,1,2 -t 240 "$NAME" -- \
  env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=1 \
  VJ_FLOW_OPT=0x4495ffe \
  VJ_SPEC_OPT_M1=0x6497ffe \
  VJ_SPEC_OPT_M6=0x44b5ffe \
  VJ_SPEC_FULL_LOGITS="$FULL_LOGITS" \
  VJ_SPEC_DRAFT=dspark \
  VJ_SPEC_PROMPTS="$PROMPTS" \
  VJ_SPEC_ARMS="$ARMS" \
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 \
  VJ_SPEC_HASH=/srv/dev/projects/ds41-iq1m/cldraft/src/tests/data/engram_hash_tables.bin \
  VJ_IQ_CARD_LIMIT_GIB=31.5 \
  VJ_SPEC_DRAFT_BYTES=2480000000 \
  VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 \
  VJ_SPEC_BIAS=/srv/dev/projects/ds41-iq1m/dshead/work/tables \
  VJ_SPEC_BODY_MODS=/srv/dev/projects/ds41-iq1m/dspark/work/mods/body \
  VJ_SPEC_HEAD_MODS=/srv/dev/projects/ds41-iq1m/accept/work/mods/head \
  /srv/dev/projects/ds41-iq1m/accept/work/b/c2/iq --no-fallback --spec \
  /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
  /srv/dev/projects/ds41-iq1m/dsdense/work/qual6/place/S315_draft240GiB.place \
  /srv/dev/projects/ds41-iq1m/clmega/work/mod/m7 \
  /srv/dev/projects/ds41-iq1m/draft/prompts.txt "$N" 2>&1 | tail -n 150
