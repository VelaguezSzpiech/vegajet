#!/bin/bash
# run_bundle1.sh   Track 3, word choice of the draft (41 against 37). The early expert fetch (44, 45) is OUT of the bundle since long3_m12k: ARMS=45,37,41,44 brings it back. One load, tuning prompts only.
# Arms: plain, 45 = plain + early fetch, 37 = drafts as before, 41 = 37 + pruned word choice, 44 = 41 + early fetch. 45 - plain and 44 - 41 pay for the fetch, 41 - 37 for the
# word choice. Differences in wording are replayed at once (VJ_SPEC_TIE_CHECK, also settles prose2 tokens 17 and 54). DRY=1: CPU checks only. The supervisor names the reason for the gate: PROOF=slug or KIND="exact: ..."; no default. VJ_LANE: default clrace3.
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; IQ=${IQ:-$W/b/c13/iq}; MODS=${MODS:-$W/mod/m17u}; TAG=${TAG:-bundle1}; L=${VJ_LANE:-clrace3}
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; PLACE=$P/dsdense/work/qual6/place/S315_draft240GiB.place
T=$P/accept/work/prompts_c2_staging.txt
if [ "${DRY:-0}" != 1 ]; then if [ -n "${KIND:-}" ]; then WHY=(-m "$KIND"); elif [ -n "${PROOF:-}" ]; then WHY=(-p "$PROOF"); else echo "set PROOF or KIND (reason for the gate)"; exit 2; fi; fi
CMD=(env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x5f5b5ffa VJ_SPEC_OPT_M1=0xdf597ffa VJ_SPEC_OPT_M6=0x5f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=1 VJ_SPEC_ROTATE=1 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=3 VJ_DSPARK_MP_T=1
  VJ_SPEC_PROMPTS="${TEXTS:-prose1,prose2,prose3,prose4}" VJ_SPEC_ARMS=${ARMS:-37,41} VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$IQ" --no-fallback --spec "$M" "$PLACE" "$MODS" "$T" 64)
python3 -I "$P/preflight.py" "${CMD[@]}"
env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${CMD[@]}" 2>&1 | grep -E "KERNEL FILES|SPEC ARMS|refused|DERIVED rows" || { echo "dry run of the whole command failed"; exit 1; } # every arm, one to six rows, three cards
if [ "${DRY:-0}" = 1 ]; then exit 0; fi
VJ_LANE=$L VJ_BATCH=0 "$P/card.sh" -d "Checks whether a faster word choice in the draft model makes answers faster: four texts, three ways of writing in one load" "${WHY[@]}" -c 0,1,2 -t 300 "$TAG" -- "${CMD[@]}" 2>&1 | tail -n 15
grep -E "MEASURED SPEC(-TIE| early fetch| dspark| plain)" "$P/$L/work/cards/$TAG.log"
