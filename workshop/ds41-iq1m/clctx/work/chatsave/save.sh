#!/bin/bash
# save.sh --cpu | one NAME ROUTE... | two NAME ROUTE... | read ONE.log TWO.log : chats keep their state on the disk.
# one = chat 1 (1,200, 300 and 31 words in one go, answers without drafts) and chat 2 (1,200 and 300 words, answers WITH drafts), both saved behind message 2, then the 1,200 words twice more: does a new text still take card memory (e75de995)? two = a new program loads both files and each chat gets the 31 words.
# Rule before any run: tools/iq_chat_save_read.py. Gate kind: exact, no speed claim. `two` after `one`. one and two end with the code of card.sh, which is that of the program.
# FREE=20 ./save.sh --cpu: only the dry runs (they write nothing) with less free room; one and two always keep 40 GB.
# read asks both codes of CARD-LOG.tsv, then the logs, and removes the files (about 26 MB) only after PASS and only those that carry the mark in these two logs.
set -euo pipefail; [ "${1:---cpu}" = --cpu ] || FREE=40; P=/srv/dev/projects/ds41-iq1m; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; D=$T/chatsavef3; S=$T/chatsave; W3=$P/clrace3/work; F=$T/saved/a.chat; G=$T/saved/b.chat; K=${1:---cpu}; N=${2:-}; shift || true; shift || true
if [ "$K" = read ]; then L=${1:?two logs}; for l in "$N" "$L"; do l=$(realpath "$l"); l=$P/${l#"$(realpath "$P")"/}; c=$(awk -F'\t' -v f="$l" '$8==f{r=$5} END{print r}' "$P/CARD-LOG.tsv"); [ "$c" = rc=0 ] || { echo "RESULT FAIL: $l ended with '${c:-no entry in CARD-LOG.tsv}'"; exit 1; }; echo "$l $c"; done; python3 -I $S/tools/iq_chat_save_read.py "$N" "$L" --remove $F $G; exit; fi
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
[ -s $D/commit ] && [ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }; mkdir -p $T/saved
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"; if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
common=(VJ_CHAT_SAVE_FREE_GB=${FREE:-40} VJ_SPEC_LONG_END=285 VJ_IQ_DENSE_P8=1 VJ_IQ_PROMPT8=0
  VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=ship-row1 VJ_SPEC_OPT_M6=ship-rows
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W3/mods/body_v9 VJ_SPEC_HEAD_MODS=$W3/mods/head_v12)
prog=("$D/iq" --no-fallback --chat "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$(realpath $D/mod)" "$P/clctx/work/chat/messages.txt" ${WORDS:-100})
one=(taskset -c 0-8,12-20 env "VJ_CHAT=a1,a2,a3;a1,a2;a1;a1" VJ_CHAT_CHECK=0 VJ_CHAT_SAVE_CHECK=1,2,0,0 VJ_CHAT_READ=tile,tile,tile,tile "VJ_CHAT_SAVE=1:$F;2:$G" VJ_CHAT_SAVE_AT=2 "${common[@]}" "${prog[@]}"); two=(taskset -c 0-8,12-20 env "VJ_CHAT=a3;a3" VJ_CHAT_CHECK=state2 VJ_CHAT_SAVE_CHECK=1,2 VJ_CHAT_READ=tile,tile "VJ_CHAT_STATE=1:$F;2:$G" "${common[@]}" "${prog[@]}")
dry() { local rc=0 o; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "$@" 2>&1) || rc=$?; grep -E "KERNEL FILES|efused|FATAL|missing" <<<"$o" | cut -c1-300 || true; echo "dry rc=$rc"; return $rc; }
case $K in
--cpu) try=("${one[@]}"); for i in "${!try[@]}"; do [[ ${try[i]} != VJ_CHAT_SAVE=* ]] || try[i]="VJ_CHAT_SAVE=1:$T/saved/dry$$-a.chat;2:$T/saved/dry$$-b.chat"; done; echo "one:"; dry "${try[@]}"; python3 -I "$P/preflight.py" "${one[@]}"; python3 -B "$P/fault_gate.py" check clctx "${one[@]}"; python3 -B "$P/fault_gate.py" check clctx "${two[@]}"
  if [ -e $F ] || [ -e $G ]; then echo "two, with the files that are there:"; dry "${two[@]}"; else echo "two: no files yet, its dry run comes when it is submitted"; fi; echo "CPU checks passed, nothing queued";;
one|two) [ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }; if [ $K = one ]; then cmd=("${one[@]}"); else cmd=("${two[@]}"); fi; dry "${cmd[@]}" || { echo "nothing submitted"; exit 1; }
  rc=0; o=$(VJ_LANE=${VJ_LANE:-clctx} VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Chats are saved to the disk and continued by a new program, also behind drafted answers: are they the same chats, no speed claim (part $K)" "$N" -- "${cmd[@]}") || rc=$?; tail -n 5 <<<"$o"; echo "part $K rc=$rc"; exit $rc;;
*) echo "--cpu | one | two | read"; exit 2;; esac
