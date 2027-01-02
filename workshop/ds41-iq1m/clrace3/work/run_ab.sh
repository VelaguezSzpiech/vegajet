#!/bin/bash
# old against new draft (body, head enqueue, commit) in one load: arms 30 / 5 (fixed depth 5), 31 / 25 (rule)
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; NAME=${1:?name}; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
PLACE=$P/dsdense/work/qual6/place/S315_draft240GiB.place; MODS=${MODS:-$P/clmega/work/mod/m15}
CMD=(env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x5f5b5ffa VJ_SPEC_OPT_M1=0x5f597ffa VJ_SPEC_OPT_M6=0x5f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=10 VJ_DSPARK_COMMIT_TRACE=1 VJ_DSPARK_MP_T=1
  VJ_SPEC_PROMPTS="${PROMPTS:-prose1,prose_p512}" VJ_SPEC_ARMS="${ARMS:-30,5,31,25}" VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=${BODY:-$P/dspark/work/mods/body_v8} VJ_SPEC_HEAD_MODS=${HEAD:-$P/dspark/work/mods/head_accept}
  ${EXTRA:-} "$W/b/${BIN:-c1}/iq" --no-fallback --spec "$M" "$PLACE" "$MODS" "${PFILE:-$P/accept/work/prompts_c2_staging.txt}" "${N:-96}")
python3 -I "$P/preflight.py" "${CMD[@]}"
if [[ ${DRY:-0} == 1 ]]; then env VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_FLOW_OPT=0x5f5b5ffa VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 "$W/b/${BIN:-c1}/iq" --no-fallback --dry "$M" "$PLACE" "$MODS" "$P/main/work/t26/in26/test-prose.in" 96; exit; fi
if [[ -n ${KIND:-} ]]; then WHY=(-m "$KIND"); else WHY=(-p "${PROOF:-dspark-body-u4-hc}"); fi
VJ_LANE=clrace3 VJ_BATCH=0 "$P/card.sh" -d "${DESC:-Does the new draft body with the deferred commit make the draft of prose cheaper than todays draft, in one load}" "${WHY[@]}" -c 0,1,2 -t 300 "$NAME" -- "${CMD[@]}" 2>&1 | tail -n 40
