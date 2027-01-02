#!/bin/bash
# start.sh --cpu | default NAME ROUTE... : start check and dry runs of merge4d with nothing named and with VJ_SPEC_STACK=off; card check of the default (chats of cs2_auto, nothing named), from chatslots.sh. The chats of ms1_r1 (short, behind p1m = 1,047,552 words, short again), p8 matrices, one arm per load.
# auto = 48 full + 92 small slots per card beside the tile buffers. Order of the four loads: s36, auto, auto, s36. Rules, fixed on 26 Dec before any run: chatslots_read.py. ROUTE for card.sh by the coordinator.
set -euo pipefail; P=/srv/dev/projects/ds41-iq1m; W=$P/clctx/work/chatslots; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; D=$T/merge4d; S=$T/merge4; W3=$P/clrace3/work; F=/srv/dev-bulk/builds/ds41-iq1m-clprefill/longctx/far/p1m; K=${1:---cpu}; N=${2:-}; shift || true; shift || true
[ "$K" != read ] || exec python3 -I $W/chatslots_read.py "$N" "$@"
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
[ -s $D/commit ] && [ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"; if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
arm() { case $1 in off) a=(VJ_SPEC_STACK=off VJ_IQ_DENSE_P8=1);; default) a=();; *) echo "off or default"; exit 2;; esac
 cmd=(taskset -c 0-8,12-20 env "${a[@]}" "VJ_CHAT=a1,a2;a2,b3;a1,a2" VJ_CHAT_READ=tile,tile,tile VJ_CHAT_CHECK=state2 VJ_CHAT_STATE=2:$F VJ_SPEC_LONG_END=285
  VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=ship-row1 VJ_SPEC_OPT_M6=ship-rows VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables
  VJ_SPEC_BODY_MODS=$W3/mods/body_v9 VJ_SPEC_HEAD_MODS=$W3/mods/head_v12 "$D/iq" --no-fallback --chat "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$(realpath $D/mod)" "$P/clctx/work/chat/messages.txt" 200); }
z=$(bash $W3/ms1/start_chat.sh $D $S 2>&1) && [ "$(grep -c '^CHAT START PASS' <<<"$z")" = 2 ] && grep -q '^ALL test_upload_refusal PASS' <<<"$z" || { grep -E "FAIL|stand-in|rror" <<<"$z" | head -5; echo "START CHECK: refused"; exit 1; }; echo "START CHECK: pass"
dry() { local rc=0 o; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "KERNEL FILES|SPEC STACK|DERIVED tile|efused|FATAL|missing" <<<"$o" | cut -c1-330 || true; echo "dry $1 rc=$rc"; return $rc; }
if [ "$K" = --cpu ]; then for k in off default; do arm $k; dry $k; python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B "$P/fault_gate.py" check clctx "${cmd[@]}"; done; echo "CPU checks passed, nothing queued"; exit; fi
[ "$K" = default ] && [ $# -gt 0 ] || { echo "default NAME ROUTE...: only this arm has a card run, route by the coordinator"; exit 2; }; arm default; d=$(dry default) || { echo "$d"; echo "nothing submitted"; exit 1; }; echo "$d"
grep -q "SPEC STACK slots per card 140: 48 of 4546560 bytes and 92 of 2498560 bytes (card 1: full ones) (default, two sizes default); dense matrices p8 (default)" <<<"$d" || { echo "not the default that was measured: nothing submitted"; exit 1; }; python3 -I -B $P/clctx/work/merge4/chatdefault_read.py test || exit 1
rc=0; VJ_LANE=${VJ_LANE:-clctx} VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Real chats, one behind a very long stored state, with the new default settings and nothing named: same state, enough free card memory, usual speed" "$N" -- "${cmd[@]}" | tail -n 5 || rc=$?
python3 -I -B $P/clctx/work/merge4/chatdefault_read.py "$P/${VJ_LANE:-clctx}/work/cards/$N.log"; exit $rc
