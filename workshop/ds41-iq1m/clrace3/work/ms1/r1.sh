#!/bin/bash
# r1.sh --cpu | NAME ROUTE... : R1 = chats with p8 matrices, 36 slots per card: a short chat, a chat behind p1m (a real tail on a BUILT state of 1,047,552 words, not a text read to 1M), the short chat once more.
# Answers: does p8 work in a chat, do lent slots come back for a new text, how much card memory does a chat really leave (and so how many slots it could have). Speeds are only told.
# From iq1m/chat-parting on (stack1pr = e75de995 plus the parting check): first card run of e75de995, and the margin at word 159 of ms1_r1b (VJ_CHAT_PARTING, place159.txt), measured behind the last chat.
# Gate kind: exact (function and state checks), no speed claim, nothing for the scoreboard. ROUTE for card.sh by the coordinator. Rules, fixed on 26 Dec before any run: r1_read.py (limits in tools/iq_chat_run.hpp).
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; D=${BUILD:-/srv/dev-bulk/builds/ds41-iq1m-clrace3/stack1pr}; S=/srv/dev-bulk/builds/ds41-iq1m-clrace3/stack1p; Q=$W/ms1/place159.txt
F=${FAR:-/srv/dev-bulk/builds/ds41-iq1m-clprefill/longctx/far/p1m}; N=${1:---cpu}; shift || true
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
[ -s $D/commit ] && [ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"; if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
cmd=(taskset -c 0-8,12-20 env VJ_IQ_DENSE_P8=1 VJ_IQ_PROMPT8=0 "VJ_CHAT=a1,a2;a2,b3;a1,a2" VJ_CHAT_READ=tile,tile,tile VJ_CHAT_CHECK=state2 VJ_CHAT_PARTING=$Q VJ_CHAT_STATE=2:$F VJ_SPEC_LONG_END=${END:-285}
  VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=ship-row1 VJ_SPEC_OPT_M6=ship-rows
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --chat "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$(realpath $D/mod)" "$P/clctx/work/chat/messages.txt" ${WORDS:-200})
z=$(bash $W/ms1/start_chat.sh $D $S 2>&1) && [ "$(grep -c '^CHAT START PASS' <<<"$z")" = 2 ] && grep -q '^ALL test_upload_refusal PASS' <<<"$z" || { grep -E "FAIL|stand-in|rror" <<<"$z" | head -5; echo "START CHECK: refused"; exit 1; }; echo "START CHECK: queues, backend chain, tile buffers and uploads pass on the stand-in device, normal and p8 matrices"
rc=0; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "KERNEL FILES|SPEC ARMS|DERIVED tile|efused|FATAL|missing" <<<"$o" | cut -c1-330 || true; echo "dry rc=$rc"; [ $rc = 0 ] || { tail -3 <<<"$o" | cut -c1-300; echo "nothing submitted"; exit 1; }
if [ "$N" = --cpu ]; then python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B "$P/fault_gate.py" check clrace3 "${cmd[@]}"; echo "CPU checks passed, nothing queued"; exit; fi
[ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=${VJ_LANE:-clrace3} VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Real chats in one program, one of them behind a very long stored state, with the more compact form of the large matrices: correct answers, card memory, no speed claim" "$N" -- "${cmd[@]}" | tail -n 5 || true
python3 -I r1_read.py "$P/${VJ_LANE:-clrace3}/work/cards/$N.log"
