#!/bin/bash
# run_early1.sh [NAME]   One row against six from the same state at every token. Setup of accept c3_engram_p2c1_m12 (same placement, code objects, masks: both cases at token 54 were there), arms 5 and 0,
# two short prompts, untimed replays with all logits after each differing arm. DRY=1: preflight only.
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m; W=$P/clprose/work; A=$P/accept/work; NAME=${1:-early1}
DOCS=prose_en_storm,prose_de_harbour,prose_fr_cafe,prose_es_mercado,prose_it_restauro,prose_pt_viagem,en_email_thinking,en_kitchen_chat,de_backen_chat,de_wohnung_chat,chat_en_hotel,chat_it_trattoria
CMD=(env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
  VJ_FLOW_OPT=0x1f5b5ffa VJ_SPEC_OPT_M1=0x1f597ffa VJ_SPEC_OPT_M6=0x1f5b5ffa VJ_ENGRAM_IO_URING=1
  VJ_IQ_EXACT=1 VJ_SPEC_REPORT_DIFF=1 VJ_IQ_EARLY_FILE="$W/coldmem/early.bin" VJ_SPEC_CAPTURE_DIR="$A/place30/in" VJ_SPEC_CAPTURE_OUT="$W/coldmem/cap" VJ_SPEC_CAPTURE_DOCS="$DOCS" VJ_SPEC_DRAFT=dspark VJ_SPEC_PROMPTS=code1 VJ_SPEC_ARMS=5
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH="$P/cldraft/src/tests/data/engram_hash_tables.bin"
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS="$P/dshead/work/tables"
  VJ_SPEC_BODY_MODS="$P/dspark/work/mods/body" VJ_SPEC_HEAD_MODS="$A/mods/head"
  "$W/b/early1/iq" --no-fallback --spec /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
  "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$A/mods/m13_staging" "$A/prompts_c2_staging.txt" 8)
python3 -I "$P/preflight.py" "${CMD[@]}"
python3 -I "$W/modcheck.py" "$A/cards/c5_c6_c7_combined_cap33.log" "$W/b/early1/iq" "$A/mods/m13_staging" "$P/dspark/work/mods/body" "$A/mods/head" | cut -c1-200
if [[ ${DRY:-0} == 1 ]]; then exec env VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 "$W/b/early1/iq" --no-fallback --dry /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$A/mods/m13_staging" "$P/main/work/t26/in26/test-prose.in" 96; fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=clprose VJ_BATCH=0 "$P/card.sh" -d "Records for twelve texts what the model knows before each attention step, to see whether missing experts can be fetched earlier" \
  -m 'exact: capture of router inputs and routes on twelve texts, no speed claim' -c 0,1,2 -t 300 "$NAME" -- "${CMD[@]}" 2>&1 | tail -n 60
