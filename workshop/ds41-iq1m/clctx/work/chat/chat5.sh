#!/bin/bash
# chat.sh --cpu | NAME "KIND: reason" : one real chat run of the joined program (iq --chat): prompt tiles + draft loop in one load.
# Chat 1: 1,200 + 300 + 31 new words. Chat 2: 2,900 + 1,300 + 22 new words, passes 4,096 words with its second message. Chat 3: the first message once more, read six words a step as before.
# Answers up to WORDS (default 200) words. Decode switches ship-row1 / ship-rows, matrices in the normal form. Rules: written in tools/iq_chat_run.hpp and read_chat.py before the run.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; B=${BUILD:-chat5}; D=$T/$B; N=${1:?NAME or --cpu}; F=${P8-}; L=${LANE:-clctx} # LANE=main: the coordinator submits
[[ ! -s $D/diff && -z $(git -C $T/ship4 status --porcelain) ]] && git -C $T/ship4 diff --quiet $(cat $D/commit) HEAD -- . ":!tests" || { echo "build from committed source first"; exit 2; }
(cd $D/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1) || { grep -E "FATAL|gate FAIL" <<<"$g" | head -5; echo "MODULE GATE: refused"; exit 1; }; echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") files pass, 0 fail"
z=$(bash $T/start_chat.sh $B $T/ship4 2>&1) && [ "$(grep -c '^CHAT START PASS' <<<"$z")" = 2 ] && grep -q '^ALL test_upload_refusal PASS' <<<"$z" || { grep -E "FAIL|stand-in|rror" <<<"$z" | head -5; echo "START CHECK: refused"; exit 1; }; echo "START CHECK: queues, backend chain, tile buffers and uploads pass on the stand-in device"
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
cmd=(taskset -c 0-8,12-20 env ${F:+VJ_IQ_DENSE_P8=$F} VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=ship-row1 VJ_SPEC_OPT_M6=ship-rows
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1 VJ_CHAT="${CHAT-a1,a2,a3;b1,b2,b3;a1}" VJ_CHAT_READ=${READ-tile,tile,six} VJ_CHAT_CHECK=${CHECK:-1} ${WINDOWS:+VJ_CHAT_WINDOWS=$WINDOWS} ${STATE:+VJ_CHAT_STATE=$STATE} ${QUALITY:+VJ_CHAT_QUALITY=$QUALITY VJ_CHAT_POSITIONS=$POSITIONS} ${LAYOUT:+VJ_CHAT_LAYOUT=$LAYOUT} VJ_SPEC_LONG_END=${END:-285}
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --chat "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$D/mod" "$P/clctx/work/chat/${TEXTS:-messages.txt}" ${WORDS:-200})
env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" > dry5.log 2>&1 || { tail -5 dry5.log | cut -c1-400; echo "DRY RUN: refused"; exit 1; }
grep -E "KERNEL FILES|SPEC ARMS|DERIVED" dry5.log | cut -c1-330
python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B "$P/fault_gate.py" check clctx "${cmd[@]}"; [[ $N != --cpu ]] || { echo "CPU checks passed, nothing queued"; exit 0; }
[ -n "${2-}" ] || { echo "kind missing"; exit 2; }
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=$L VJ_BATCH=0 "$P/card.sh" -c 0,1,2 -t 300 -m "$2" -d "${ABOUT:-A real chat of three messages in one program: fast prompt reading, then writing with the draft model, state kept from message to message; checks the handover and shows words per second}" "$N" -- "${cmd[@]}" | tail -n 5
R=read_chat.py; [ -z "${LAYOUT-}" ] || R=read_layout.py; [ -z "${WINDOWS-}" ] || R=read_windows.py; python3 -I ${READER:-$R} "${POSITIONS:-$P/$L/work/cards/$N.log}"
