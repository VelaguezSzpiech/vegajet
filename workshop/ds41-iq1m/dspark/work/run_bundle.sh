#!/bin/bash
# run_bundle.sh NAME: bundled mega6 draft run with our merged binary (our arms 5,0 + accept arms 10,11,12)
set -u
P=/srv/dev/projects/ds41-iq1m; W=$P/dspark/work; n=${1:?name}
PROMPTS=${VJ_SPEC_PROMPTS:-prose1,prose2,prose3,prose4,prose5,prose6,code1,code2}
ARMS=${VJ_SPEC_ARMS:-5,0,10,11,12}
N=${N:-96}
VJ_LANE=dspark VJ_BATCH=0 $P/card.sh \
  -d "Compare fixed depth 5 and shipped adaptive against renewal-reward fused-confidence and pre-draft skip policy on mega6 base across 6 prose and 2 code prompts, checking exact greedy parity and token-87 margins" \
  -p accept-rr-fused-policy -c 0,1,2 -t 300 "$n" -- \
  env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=1 \
  VJ_FLOW_OPT=0x4495ffe \
  VJ_SPEC_OPT_M1=0x6497ffe \
  VJ_SPEC_OPT_M6=0x44b5ffe \
  VJ_SPEC_DRAFT=dspark \
  ${VJ_SPEC_FULL_LOGITS:+VJ_SPEC_FULL_LOGITS=$VJ_SPEC_FULL_LOGITS} \
  VJ_SPEC_PROMPTS="$PROMPTS" \
  VJ_SPEC_ARMS="$ARMS" \
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 \
  VJ_SPEC_HASH=$P/dspark/src/tests/data/engram_hash_tables.bin \
  VJ_IQ_CARD_LIMIT_GIB=31.5 \
  VJ_SPEC_DRAFT_BYTES=2480000000 \
  VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 \
  VJ_SPEC_BIAS=$P/dshead/work/tables \
  VJ_SPEC_BODY_MODS=${VJ_SPEC_BODY_MODS:-$W/mods/body_v3} \
  VJ_SPEC_HEAD_MODS=$W/mods/head_accept \
  $W/iq6 --no-fallback --spec \
  /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
  $P/dsdense/work/qual6/place/S315_draft240GiB.place \
  $P/clmega/work/mod/m7 \
  $W/all_prompts.txt "$N" 2>&1 | tail -n 150
