#!/bin/bash
# run_trace1.sh   Trace of real draft steps on six held-out prose texts (arm 25, staging 9ddc48ad), one line per step, card memory read passively from sysfs. NO speed claim.
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m; W=$P/clprose/work; NAME=${1:-trace1}; N=64; ARMS=25
IQ=$P/clmega/work/b/st2/iq; MODS=$P/clmega/work/mod/m15; PLACE=$P/dsdense/work/qual6/place/S315_draft240GiB.place
PROMPTS=prose_en_storm,prose_de_harbour,prose_fr_cafe,en_email_thinking,de_backen_chat,chat_it_trattoria
CMD=(env
  VJ_IQ_VERIFY_FLOW=1
  VJ_CODE_BOTH=1
  VJ_FLOW_KA_VRAM=pool
  VJ_IQ_PLANAR=0
  VJ_IQ_PLANAR_Q1=0
  VJ_FLOW_OPT=0x5f5b5ffa
  VJ_SPEC_OPT_M1=0xdf597ffa
  VJ_SPEC_OPT_M6=0x5f5b5ffa
  VJ_ENGRAM_IO_URING=1
  VJ_ENGRAM_PIN_SCALES=1
  VJ_SPEC_STEP_LOG=1
  VJ_STEP_TIMELINE=1
  VJ_STEP_TIMELINE_FILE="$W/traces/$NAME.tsv"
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
  "$IQ" --no-fallback --spec
  /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
  "$PLACE"
  "$MODS"
  "$W/prompts_held20.txt" "$N"
)

python3 -I "$P/preflight.py" "${CMD[@]}"
if [[ "${DRY:-0}" == "1" ]]; then
  env \
    VJ_IQ_CARD_LIMIT_GIB=31.5 \
    VJ_SPEC_DRAFT_BYTES=2480000000 \
    VJ_ENGRAM_IO_URING=1 \
    VJ_ENGRAM_PIN_SCALES=1 \
    "$IQ" --no-fallback --dry \
    /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
    "$PLACE" \
    "$MODS" \
    "$P/main/work/t26/in26/test-prose.in" "$N"
  exit 0
fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
rm -f "$W/traces/$NAME.tsv"
( while :; do echo "$(date +%s.%N | cut -c1-14) $(cat /sys/class/drm/card*/device/mem_info_vram_used | tr '\n' ' ')"; sleep 0.5; done > "$W/traces/$NAME.vram" ) & S=$!
trap 'kill $S' EXIT
VJ_LANE=clprose VJ_BATCH=0 "$P/card.sh" -d "Records where the time goes while the model writes prose with drafts, on six texts nobody used for choosing" \
  -m 'trace: parts of real draft steps on held-out prose, no speed claim' -c 0,1,2 -t 300 "$NAME" -- "${CMD[@]}" 2>&1 | tail -n 60
