#!/bin/bash
exec >> /srv/dev/projects/ds41-iq1m/dspark/work/trace_submit.log 2>&1
# run_trace.sh NAME: exact/timing run with VJ_DSPARK_COMMIT_TRACE=1 to split commit host phases.
# Waits until clmega/clint combined run is no longer waiting (card.sh refuses 3-card runs while it waits).
set -u
P=/srv/dev/projects/ds41-iq1m; W=$P/dspark/work; n=${1:?name}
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
PROMPTS=${VJ_SPEC_PROMPTS:-prose1,code2}
ARMS=${VJ_SPEC_ARMS:-5,0}
N=${N:-48}
exec env VJ_LANE=dspark VJ_BATCH=0 $P/card.sh \
  -d "Measures the upload, enqueue, submit and wait phases inside one draft ring commit on prose and code" \
  -m "exact: draft commit phase trace with opt-in VJ_DSPARK_COMMIT_TRACE on prose1 and code2" \
  -c 0,1,2 -t 300 "$n" -- \
  env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=1 \
  VJ_FLOW_OPT=0x4495ffe \
  VJ_SPEC_OPT_M1=0x6497ffe \
  VJ_SPEC_OPT_M6=0x44b5ffe \
  VJ_SPEC_DRAFT=dspark \
  VJ_DSPARK_COMMIT_TRACE=1 \
  VJ_SPEC_PROMPTS="$PROMPTS" \
  VJ_SPEC_ARMS="$ARMS" \
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 \
  VJ_SPEC_HASH=$P/dspark/src/tests/data/engram_hash_tables.bin \
  VJ_IQ_CARD_LIMIT_GIB=31.5 \
  VJ_SPEC_DRAFT_BYTES=2480000000 \
  VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 \
  VJ_SPEC_BIAS=$P/dshead/work/tables \
  VJ_SPEC_BODY_MODS=$W/mods/body \
  VJ_SPEC_HEAD_MODS=$W/mods/head_accept \
  $W/iq3 --no-fallback --spec \
  /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
  $P/dsdense/work/qual6/place/S315_draft240GiB.place \
  $P/clmega/work/mod/m7 \
  $W/all_prompts.txt "$N" >> $W/trace_submit.log 2>&1
