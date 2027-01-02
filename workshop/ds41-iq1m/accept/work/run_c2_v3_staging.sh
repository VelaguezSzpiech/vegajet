#!/bin/bash
# Combined Cycle 2 V3 + UPDATE 126 (Layer-0-before-L1 + L1->L14 split + 1-thr io_uring) card run
# on overnight/staging 9caa4166 (mega12, mod/m10).
# Arms in ONE load:
#   plain                     (raw 1-row baseline, Layer-0-first + L1->L14 split + io_uring)
#   15: dspark-depth-5-engram-ahead (control: legacy kEngramAhead=1, non-split)
#   5:  dspark-depth-5        (new: Layer-0-first + L1->L14 split + 1-thr io_uring)
#   0:  dspark-adaptive       (shipped policy + new Engram overlap)
#   12: dspark-rr-fused-skip  (Cycle 2 V3 policy + new Engram overlap)
# Prompts: prose1 (25 tok) + prose_p512 (512 tok), N=96 tokens each (stays <75 C per UPDATE 119.4).
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m
W=$P/accept/work
NAME="${1:-c2_v3_engram_m12}"
PROMPTS="${VJ_SPEC_PROMPTS:-prose1,prose_p512}"
ARMS="${VJ_SPEC_ARMS:-15,5,0,12}"
N="${N:-96}"
FULL_LOGITS="${VJ_SPEC_FULL_LOGITS:-0}"
STEP_LOG="${VJ_SPEC_STEP_LOG:-1}"
IO_URING="${VJ_ENGRAM_IO_URING:-1}"
OPT_M1="${VJ_SPEC_OPT_M1:-0x1f597ffa}"
OPT_M6="${VJ_SPEC_OPT_M6:-0x1f5b5ffa}"
PROOF="${VJ_SPEC_PROOF:-accept-predraft-skip}"

CMD=(env
  VJ_IQ_VERIFY_FLOW=1
  VJ_CODE_BOTH=1
  VJ_FLOW_KA_VRAM=pool
  VJ_IQ_PLANAR=0
  VJ_IQ_PLANAR_Q1=0
  VJ_FLOW_OPT="$OPT_M6"
  VJ_SPEC_OPT_M1="$OPT_M1"
  VJ_SPEC_OPT_M6="$OPT_M6"
  VJ_ENGRAM_IO_URING="$IO_URING"
  VJ_SPEC_STEP_LOG="$STEP_LOG"
  VJ_SPEC_FULL_LOGITS="$FULL_LOGITS"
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
  "$W/b/c3/iq" --no-fallback --spec
  /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
  "$P/dsdense/work/qual6/place/S315_draft240GiB.place"
  "$P/clmega/work/mod/m10"
  "$W/prompts_c2_staging.txt" "$N"
)

python3 -I "$P/preflight.py" "${CMD[@]}"
if [[ "${DRY:-0}" == "1" ]]; then
  "$W/b/c3/iq" --no-fallback --dry \
    /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
    "$P/dsdense/work/qual6/place/S315_draft240GiB.place" \
    "$P/clmega/work/mod/m10" \
    "$W/prompts_c2_staging.txt" "$N"
  exit 0
fi
until awk '/MemAvailable/{exit !($2 >= 40*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=accept VJ_BATCH=0 "$P/card.sh" \
  -d "Measures Cycle 2 V3 plus Layer-0-before-L1 L1-to-L14 Engram split and 1-thread io_uring against kEngramAhead=1 and plain on mega12 across short and 512-token prose prompts" \
  -p "$PROOF" \
  -c 0,1,2 -t 300 "$NAME" -- "${CMD[@]}" 2>&1 | tail -n 150
