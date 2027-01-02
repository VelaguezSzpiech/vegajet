#!/bin/bash
# run_adaptive.sh [1|2|all]   Track 3, the deciding run: 20 held-out texts (64 in, 64 out), plain / today's drafts (25) / adaptive (40), order rotated from text to text,
# body v9, near-tie diagnosis after each text. Two loads of ten texts (loading alone takes about 100 of the 300 s). DRY=1: CPU checks only.
# The supervisor names the reason for the gate: PROOF=slug or KIND="exact: ..."; no default. VJ_LANE: default clrace3.
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; IQ=${IQ:-$W/b/c9/iq}; MODS=${MODS:-$P/clmega/work/mod/m17}; TAG=${TAG:-adapt1}
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; PLACE=$P/dsdense/work/qual6/place/S315_draft240GiB.place
if [ "${DRY:-0}" != 1 ]; then if [ -n "${KIND:-}" ]; then WHY=(-m "$KIND"); elif [ -n "${PROOF:-}" ]; then WHY=(-p "$PROOF"); else echo "set PROOF or KIND (reason for the gate)"; exit 2; fi; fi
parts=${1:-all}; [ "$parts" = all ] && parts="1 2"; logs=()
for part in $parts; do
  PROMPTS=$(awk -v p="$part" '(p==1)==(NR<=10){printf "%s%s",(c++?",":""),$1}' "$P/accept/work/prompts_held20.txt")
  CMD=(env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x5f5b5ffa VJ_SPEC_OPT_M1=0xdf597ffa VJ_SPEC_OPT_M6=0x5f5b5ffa
    VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=1 VJ_SPEC_ROTATE=1 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=3 VJ_DSPARK_MP_T=1
    VJ_SPEC_PROMPTS="$PROMPTS" VJ_SPEC_ARMS="${ARMS:-25,40}" VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
    VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$P/dspark/work/mods/head_accept
    "$IQ" --no-fallback --spec "$M" "$PLACE" "$MODS" "$P/accept/work/prompts_held20.txt" 64)
  python3 -I "$P/preflight.py" "${CMD[@]}"
  if [ "${DRY:-0}" = 1 ]; then env VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_FLOW_OPT=0x5f5b5ffa VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 "$IQ" --no-fallback --dry "$M" "$PLACE" "$MODS" "$P/main/work/t26/in26/test-prose.in" 64 | tail -5; continue; fi
  L=${VJ_LANE:-clrace3}
  VJ_LANE=$L VJ_BATCH=0 "$P/card.sh" -d "Decides whether adaptive drafting keeps unseen prose at plain speed or better: ten new texts, three ways of writing in one load, part $part of 2" "${WHY[@]}" -c 0,1,2 -t 300 "${TAG}_$part" -- "${CMD[@]}" 2>&1 | tail -n 15
  logs+=("$P/$L/work/cards/${TAG}_$part.log")
done
[ "${DRY:-0}" = 1 ] || python3 "$W/adapt_table.py" "${logs[@]}"
