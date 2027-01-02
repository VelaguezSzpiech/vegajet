#!/bin/bash
# run_long1.sh   Track 3: drafts on REAL long text. Every arm writes on from the same kept state (12,288 words read by clctx --long, copied to clrace3-state).
# TEXT=m12k (man pages, state there) or p12k (papers; state from read_prose.sh). Arms: plain, 37 = today's drafts, 41 = + word choice, 44 = + early fetch, 45 = plain + early fetch.
# 46 = plain a second time: shows whether plain itself repeats. BITS=1: checksum of every logit row of the timed steps (exactness runs only, costs time).
# ROUTES=1: experts of every step in the log (FLOWL lines), for simulations; no speed run.
# Rests: before the words behind the state and before the clock of every arm until memory 54 and junction 56; new in c13 also before each
# reading step above memory 66 or junction 74 (long3_m12k stopped inside a reading at junction 83).
# unionorder (bit 45) is on in ALL arms: without it steps of 2 to 6 rows depend on thread timing above 4,096 index rows. DRY=1: CPU checks only.
# The supervisor names the reason for the gate: KIND="trace: ..." or PROOF=slug; no default. Limits: END s for the last arm, card.sh 300 s.
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; IQ=${IQ:-$W/b/c13/iq}; MODS=${MODS:-$W/mod/m17u}; TEXT=${TEXT:-m12k}; TAG=${TAG:-long4_$TEXT}; L=${VJ_LANE:-clrace3}
S=${STATE:-/srv/dev-bulk/vj-ds41-swarm/clrace3-state/$([ $TEXT = m12k ] && echo n12k || echo $TEXT).state}
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; PLACE=$P/dsdense/work/qual6/place/S315_draft240GiB.place
[ "$(git -C $P/clrace3/src rev-parse HEAD)" = "$(cat $W/b/c13/commit)" ] && [ ! -s $W/b/c13/diff ] || echo "note: build c13 is not from the committed HEAD"
"$W/b/c13/test_spec_long" "$W/long/${TEXT}_on" "$S" # state, checksum and places, before any card is asked for
if [ "${DRY:-0}" != 1 ]; then if [ -n "${KIND:-}" ]; then WHY=(-m "$KIND"); elif [ -n "${PROOF:-}" ]; then WHY=(-p "$PROOF"); else echo "set PROOF or KIND (reason for the gate)"; exit 2; fi; fi
CMD=(env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=0x2000df597ffa VJ_SPEC_OPT_M6=0x20005f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=${BITS:-0} VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=1 VJ_SPEC_ROTATE=1 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_LONG=$W/long/${TEXT}_on VJ_SPEC_LONG_STATE=$S VJ_SPEC_LONG_AT="${AT:-12480,12864}" VJ_SPEC_LONG_END=${END:-280}
  ${ROUTES:+VJ_IQ_LAYER_DUMP=1}
  VJ_SPEC_PROMPTS=prose1 VJ_SPEC_ARMS=${ARMS:-45,46,41} VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$IQ" --no-fallback --spec "$M" "$PLACE" "$MODS" "$P/accept/work/prompts_c2_staging.txt" ${WORDS:-192})
python3 -I "$P/preflight.py" "${CMD[@]}"
env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${CMD[@]}" 2>&1 | grep -E "KERNEL FILES|SPEC ARMS|refused|DERIVED rows" || { echo "dry run of the whole command failed"; exit 1; } # every arm, one to six rows, three cards
if [ "${DRY:-0}" = 1 ]; then exit 0; fi
VJ_LANE=$L VJ_BATCH=0 "$P/card.sh" -d "Writing on inside a real text of 12,000 words: how fast with and without the draft model, and how often experts must come from main memory" "${WHY[@]}" -c 0,1,2 -t 300 "$TAG" -- "${CMD[@]}" 2>&1 | tail -n 15
grep -E "MEASURED SPEC(-TIE|-EQUAL| early fetch| dspark| plain| counts| draft cost| LONG)|SPEC LONG" "$P/$L/work/cards/$TAG.log"
