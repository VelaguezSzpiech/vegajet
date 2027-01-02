#!/bin/bash
# Ready-to-run bundled Cycle 1 + Cycle 2 3-card experiment on mega6 (f174b892)
set -euo pipefail
NAME="${1:-rr_skip_mega6_v3}"
PROMPTS="${VJ_SPEC_PROMPTS:-prose1,prose2,prose3,prose4,prose5,prose6,code1,code2}"
ARMS="${VJ_SPEC_ARMS:-5,0,10,11,12}"
N="${N:-96}"

VJ_LANE=accept VJ_BATCH=0 /srv/dev/projects/ds41-iq1m/card.sh \
  -d "Compare renewal-reward fused-confidence adaptive depth and zero-cost pre-draft skip against fixed depth-5 and shipped adaptive on six prose and two code prompts for speed and exact parity" \
  -m "fix: rr_skip_mega6_v2 verify wait_idle fix in Tp3Body::commit_build_ring and measure bundled Cycle 1+2 arms 5,0,10,11,12 exact greedy parity and tok/s on mega6" \
  -c 0,1,2 -t 300 "$NAME" -- \
  env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=1 \
  VJ_FLOW_OPT=0x4495ffe \
  VJ_SPEC_OPT_M1=0x6497ffe \
  VJ_SPEC_OPT_M6=0x44b5ffe \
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
