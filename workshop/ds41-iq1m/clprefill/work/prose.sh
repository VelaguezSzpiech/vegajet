#!/bin/bash
# prose.sh --cpu | NAME ROUTE... : the running draft loop on real prose (p12k, 12,480 and 12,864 words of context), today against csarows + dense p8, in turn in one load.
# Arms: plain, then 41 = today's drafts (dspark-lazy-prune, 87.7 tok/s in prose_p12k), 141 = the same with both switches, 141, 41 (A B B A; the place turns the order).
# The matrices are rewritten at their address between two arms (VJ_IQ_DENSE_P8=3): no second copy, no expert leaves the cards. unionorder is on in all arms, as in prose_p12k.
# EXTRA, not part of the proof: a third place (12,672 words) with today's arm 41 against 44 (early expert fetch), 41 44 44 41. Forecast 62 to 406 us per step (clctx m2/credit.log).
# It comes last, so it takes neither time nor expert cache from the proof; what does not fit before END is left out and named. LAST= AT=12480,12864 runs without it.
# ROUTE = -p PROOF or -m "KIND" for card.sh, by the coordinator. Rules, fixed on 26 Dec before the run: prose_read.py
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; D=${BUILD:-/srv/dev-bulk/builds/ds41-iq1m-clprefill/draft1}; N=${1:---cpu}; shift || true
S=/srv/dev-bulk/vj-ds41-swarm/clrace3-state/p12k.state; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
[ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail; not in the list: $(grep -c 'not listed' <<<"$g") kernels"
if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
cmd=(env VJ_IQ_DENSE_P8=3 VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=0x2000df597ffa VJ_SPEC_OPT_M6=0x20005f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=1 VJ_SPEC_ROTATE=1 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_LONG=$W/long/p12k_on VJ_SPEC_LONG_STATE=$S VJ_SPEC_LONG_AT="${AT:-12480,12864,12672}" VJ_SPEC_LONG_END=${END:-280}
  VJ_SPEC_PROMPTS=prose1 VJ_SPEC_ARMS=${ARMS:-41,141,141,41} VJ_SPEC_LAST_ARMS=${LAST-41,44,44,41} VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$D/mod" "$P/accept/work/prompts_c2_staging.txt" ${WORDS:-192})
if [ "$N" = --cpu ]; then env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1 | grep -E "KERNEL FILES|SPEC ARMS|efused|DERIVED|gate|FATAL|missing" | cut -c1-330; rc=${PIPESTATUS[0]}; echo "dry rc=$rc"; [ $rc = 0 ] || exit 1; python3 -I "$P/preflight.py" "${cmd[@]}"; exit; fi
[ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=clprefill VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Prose with the draft model: today against the faster attention and dense kernels in one load, same bits demanded. Extra, not part of the proof: early expert fetch, forecast only 62 to 406 us per step" "$N" -- "${cmd[@]}" | tail -n 5
python3 prose_read.py "cards/$N.log"
