#!/bin/bash
# Cycle 4: general held-out balanced placement vs S315_draft240GiB on held-out prose/code prompts.
# Arms in ONE load: 5 = dspark-depth-5, 12 = dspark-rr-fused-skip. Binary b/c4/iq = be12483e (mega12+engram).
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m
W=$P/accept/work
NAME="${1:-c5_balplace_p2c1}"
PROMPTS="${VJ_SPEC_PROMPTS:-prose_p512,prose2,code1}"
ARMS="${VJ_SPEC_ARMS:-5,12}"
N="${N:-96}"
PROOF="${VJ_SPEC_PROOF:-accept-balanced-placement}"
PLACE="${PLACE:-$W/S315_draft240GiB_bal_w05.place}"

CMD=(env
  VJ_IQ_VERIFY_FLOW=1
  VJ_CODE_BOTH=1
  VJ_FLOW_KA_VRAM=pool
  VJ_IQ_PLANAR=0
  VJ_IQ_PLANAR_Q1=0
  VJ_FLOW_OPT=0x1f5b5ffa
  VJ_SPEC_OPT_M1=0x1f597ffa
  VJ_SPEC_OPT_M6=0x1f5b5ffa
  VJ_ENGRAM_IO_URING=1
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
  "$W/b/c4/iq" --no-fallback --spec
  /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
  "$PLACE"
  "$P/clmega/work/mod/m10"
  "$W/prompts_c2_staging.txt" "$N"
)

python3 -I "$P/preflight.py" "${CMD[@]}"
if [[ "${DRY:-0}" == "1" ]]; then
  "$W/b/c4/iq" --no-fallback --dry \
    /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
    "$PLACE" \
    "$P/clmega/work/mod/m10" \
    "$P/main/work/t26/in26/test-prose.in" "$N"
  exit 0
fi
until awk '/MemAvailable/{exit !($2 >= 40*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=accept VJ_BATCH=0 "$P/card.sh" \
  -d "Tests whether a general balanced expert placement reduces cold expert misses and raises speculative decode speed on held-out prose and code prompts without changing results" \
  -p "$PROOF" \
  -c 0,1,2 -t 300 "$NAME" -- "${CMD[@]}" 2>&1 | tail -n 150
