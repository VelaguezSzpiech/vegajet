#!/bin/bash
# save1m.sh --cpu | one|two|three NAME ROUTE... | read ONE.log TWO.log THREE.log : a chat near the longest context keeps its state on the disk. Rule, fixed before any run: save1m_read.py.
# one   = the chat goes on from the kept state p1m (1,047,552 words): message of 300 words, drafted answer, message of 31 words, drafted answer, FIRST SAVE (about 948 MB); then message of 22 words in one go, not saved, and there
#         the state check: distribution against the text behind p1m read at once with normal math. A cut-off loses the check last begun, never the file.
# two   = a new program loads the file from the drive, gets the same 22 words (must be the distribution of `one` bit for bit, so its check holds here too), drafted answer, ADDED SAVE of the new rows only.
# three = a third program loads the file of two pieces from the drive, gets 31 words and answers. If time is short on the cards, this is the part to leave out.
# Before two and three the file is loaded once on the CPU, cold and warm (filetime.cpp, times in NAME.load), and only our two files are taken out of the page cache again, so the program itself reads them from the drive.
# Gate kind exact, no speed claim, lane main (order of the coordinator). 40 GB stay free on the drive or nothing starts. read removes the files only after PASS and only if they carry the mark of these logs.
set -euo pipefail; P=/srv/dev/projects/ds41-iq1m; W=$P/clctx/work/chatsave; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; D=$T/chatsavef3; S=$T/chatsave; W3=$P/clrace3/work; X=$T/save1m/filetime; F=${FILE:-$T/saved/far1m.chat}; B=/srv/dev-bulk/builds/ds41-iq1m-clprefill/longctx/far/p1m
K=${1:---cpu}; N=${2:-}; shift || true; shift || true; [ -z "${FILE:-}" ] || [ "$K" = --cpu ] || { echo "FILE is only for --cpu"; exit 2; }
if [ "$K" = read ]; then ls=("$N" "$@"); [ ${#ls[@]} = 3 ] || { echo "three logs"; exit 2; }; for l in "${ls[@]}"; do l=$(realpath "$l"); l=$P/${l#"$(realpath "$P")"/}; c=$(awk -F'\t' -v f="$l" '$8==f{r=$5} END{print r}' "$P/CARD-LOG.tsv"); [ "$c" = rc=0 ] || { echo "RESULT FAIL: $l ended with '${c:-no entry in CARD-LOG.tsv}'; the files stay"; exit 1; }; echo "$l $c"; done
  python3 -I $W/save1m_read.py "${ls[@]}" --remove $F; exit; fi
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; Q=$P/dsdense/work/qual6/place/S315_draft240GiB.place
[ -s $D/commit ] && [ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }; mkdir -p $T/saved $T/save1m
if [ ! -x $X ] || [ $W/filetime.cpp -nt $X ]; then (cd $S; [ "$(git rev-parse HEAD)" = "$(cat $D/commit)" ] && [ -z "$(git status --porcelain)" ] || { echo "worktree is not the build"; exit 1; }; nice -n19 taskset -c 0-8,12-20 g++ -std=c++17 -O3 -DNDEBUG -fopenmp -I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm $W/filetime.cpp $(ls $D/obj/*.o | grep -v iq_prefill_decode) -o $X -lpthread -ldl); fi
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"; if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
common=(VJ_CHAT_SAVE_CHECK=2 VJ_CHAT_SAVE_FREE_GB=40 VJ_SPEC_LONG_END=285 VJ_IQ_DENSE_P8=1 VJ_IQ_PROMPT8=0
  VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=ship-row1 VJ_SPEC_OPT_M6=ship-rows
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W3/mods/body_v9 VJ_SPEC_HEAD_MODS=$W3/mods/head_v12)
prog=("$D/iq" --no-fallback --chat "$M" "$Q" "$(realpath $D/mod)" "$P/clctx/work/chat/messages.txt" 100); go=(taskset -c 0-8,12-20 env)
part() { case $1 in one) cmd=("${go[@]}" VJ_CHAT=a2,a3,b3 VJ_CHAT_CHECK=state1 "VJ_CHAT_STATE=1:$B" "VJ_CHAT_SAVE=1:$F" VJ_CHAT_SAVE_AT=2);; two) cmd=("${go[@]}" VJ_CHAT=b3 VJ_CHAT_CHECK=0 "VJ_CHAT_STATE=1:$F" "VJ_CHAT_SAVE=1:$F");; three) cmd=("${go[@]}" VJ_CHAT=a3 VJ_CHAT_CHECK=0 "VJ_CHAT_STATE=1:$F");; *) return 1;; esac; cmd+=("${common[@]}" "${prog[@]}"); }
dry() { local rc=0 o; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "KERNEL FILES|efused|FATAL|missing" <<<"$o" | cut -c1-400 || true; echo "dry $1 rc=$rc"; return $rc; }
case $K in
--cpu) for k in one two three; do part $k; if [ $k = one ] && [ -e $F ]; then echo "one: $F is there already"; elif [ $k != one ] && [ ! -e $F ]; then echo "$k: no file yet, its dry run comes when it is submitted"; else dry $k; fi; python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B "$P/fault_gate.py" check main "${cmd[@]}"; done; echo "CPU checks passed, nothing queued";;
one|two|three) [ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }; part $K; dry $K || { echo "nothing submitted"; exit 1; }
  if [ $K != one ]; then nice -n19 taskset -c 0-8,12-20 $X cold $F "$M" "$Q" | tee "$W/$N.load"; fi
  rc=0; o=$(VJ_LANE=${VJ_LANE:-main} VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "A chat of about one million words is saved to the disk and continued by a new program: is it the same chat, how long do saving and loading take (part $K)" "$N" -- "${cmd[@]}") || rc=$?; tail -n 5 <<<"$o"; echo "part $K rc=$rc"; exit $rc;;
*) echo "--cpu | one | two | three | read"; exit 2;; esac
