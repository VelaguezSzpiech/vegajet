#!/bin/bash
# Card exact+trace run for body FP8 wq_a/wkv + split-K main_proj + swizzled attn_rp + barrier overlap.
set -u
exec >> /srv/dev/projects/ds41-iq1m/dspark/work/bundle_abc2_submit.log 2>&1
P=/srv/dev/projects/ds41-iq1m; W=$P/dspark/work; n=${1:?name}
TARGET=$(date -d 'today 05:51:40' +%s)
while [ "$(date +%s)" -lt "$TARGET" ]; do sleep 5; done
for i in $(seq 360); do
  awk '/MemAvailable/{exit !($2 >= 40*1048576)}' /proc/meminfo && break
  sleep 10
done
for i in $(seq 120); do
  if ! gpuq status 2>/dev/null | python3 -I -c "
import json,sys
try:
 d=json.load(sys.stdin)
 sys.exit(0 if any(j.get('state')=='waiting' and j.get('purpose','').startswith(('lane-clmega-','lane-clint-')) for j in d.get('jobs',[])) else 1)
except Exception:
 sys.exit(1)"; then break; fi
  sleep 10
done
PROMPTS=${VJ_SPEC_PROMPTS:-prose1,prose2}
ARMS=${VJ_SPEC_ARMS:-5}
N=${N:-48}
VJ_LANE=dspark VJ_BATCH=0 $P/card.sh \
  -d "Checks exactness and draft-step time of FP8 body projections, split-K main projection and swizzled attention" \
  -m "exact: verify FP8 body wq_a-wkv, split-K main_proj and swizzled attn on prose tokens with commit trace" \
  -c 0,1,2 -t 300 "$n" -- \
  env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=1 \
  VJ_FLOW_OPT=0x4495ffe \
  VJ_SPEC_OPT_M1=0x6497ffe \
  VJ_SPEC_OPT_M6=0x44b5ffe \
  VJ_SPEC_DRAFT=dspark \
  VJ_DSPARK_MP_T=1 \
  VJ_DSPARK_COMMIT_TRACE=1 \
  VJ_SPEC_PROMPTS="$PROMPTS" \
  VJ_SPEC_ARMS="$ARMS" \
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 \
  VJ_SPEC_HASH=$P/dspark/src/tests/data/engram_hash_tables.bin \
  VJ_IQ_CARD_LIMIT_GIB=31.5 \
  VJ_SPEC_DRAFT_BYTES=2480000000 \
  VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 \
  VJ_SPEC_BIAS=$P/dshead/work/tables \
  VJ_SPEC_BODY_MODS=$W/mods/body_v5 \
  VJ_SPEC_HEAD_MODS=$W/mods/head_accept \
  $W/iq10 --no-fallback --spec \
  /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
  $P/dsdense/work/qual6/place/S315_draft240GiB.place \
  $P/clmega/work/mod/m7 \
  $W/all_prompts.txt "$N"
