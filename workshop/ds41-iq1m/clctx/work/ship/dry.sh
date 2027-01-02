#!/bin/bash
# dry.sh "" | 1 : dry run (no cards) of the draft loop of ship1/ with the matrices in normal form or stored as p8 (VJ_IQ_DENSE_P8=1); command as in clprefill/work/prose.sh
set -euo pipefail; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; D=/srv/dev-bulk/builds/ds41-iq1m-clctx/ship1; F=${1-}; ARMS=${ARMS-41}; LAST=
S=/srv/dev-bulk/vj-ds41-swarm/clrace3-state/p12k.state; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
cmd=(env VJ_IQ_DENSE_P8=$F VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=0x2000df597ffa VJ_SPEC_OPT_M6=0x20005f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=1 VJ_SPEC_ROTATE=1 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_LONG=$W/long/p12k_on VJ_SPEC_LONG_STATE=$S VJ_SPEC_LONG_AT="${AT:-12480,12864,12672}" VJ_SPEC_LONG_END=${END:-280}
  VJ_SPEC_PROMPTS=prose1 VJ_SPEC_ARMS=${ARMS:-41,141,141,41} VJ_SPEC_LAST_ARMS=${LAST-41,44,44,41} VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$D/mod" "$P/accept/work/prompts_c2_staging.txt" ${WORDS:-192})
env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1 | grep -E "SPEC ARMS|efused|DERIVED|FATAL|missing|PASS" | cut -c1-330; echo "rc=${PIPESTATUS[0]}"
