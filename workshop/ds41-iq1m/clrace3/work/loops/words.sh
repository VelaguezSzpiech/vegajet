#!/bin/bash
# words.sh short|1m|1mq|1mn|12kq --cpu | NAME ROUTE... : which words do we write at the places of the scoreboard? Default of --spec, 192 words, one plain and one drafted pass per place, words printed behind the clock (VJ_SPEC_WORDS=1). Read by words.py.
# short: p-trial, p-anne, p-immensee as on the scoreboard, then the replacement candidate q-trial (same novel, question at the end). 1m: the four places of p1m and pn1m, both states in one load like look1m.
# 1mq: only if words.py calls a 1M place a loop: candidates p1q and pnq at 1,047,744 (same states, the last words are a question). RULE, fixed before any run: a place whose PLAIN pass repeats 10 % or more of its 8-word pieces is replaced; a candidate is taken if it has under 10 %, never by its speed.
# 12kq: the words of pnq@1047744 and pn1m@1047936 again behind the same 12,288 words of the novel but WITHOUT the page repeated 51 times: does the page make the loops? No place of the scoreboard.
# 1mn: six more candidates for the novel side, all behind the state pn1m (mkcand.py), order and rule in pick.py, fixed before the run. A real 1M text is still not read: the state is a page repeated 51 times and 12,288 words of the novel.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; D=${BUILD:-$Z/words1}; F=/srv/dev-bulk/builds/ds41-iq1m-clprefill/longctx/far; Q=$Z/wordtexts; K=${1:?short, 1m, 1mq or 1mn}; N=${2:---cpu}; shift; shift || true
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; X=$P/accept/work/prompts_c2_staging.txt
for v in VJ_SPEC_FIXED VJ_SPEC_LOOK VJ_IQ_CACHE_SLOTS VJ_IQ_CACHE_SPLIT VJ_IQ_DENSE_P8 VJ_SPEC_STACK VJ_SPEC_SLOTS VJ_SPEC_OPT_M1 VJ_SPEC_OPT_M6; do [ -z "${!v+x}" ] || { echo "$v is set in this shell: the run is of the default"; exit 2; }; done
case $K in short) L=(VJ_SPEC_PACED=1 VJ_SPEC_PROMPTS=p-trial,p-anne,p-immensee,q-trial); X=$PWD/short.txt; w="1,200 words of a novel, four texts";;
 1m) L=("VJ_SPEC_LONG=$F/pn1m;$F/p1m" "VJ_SPEC_LONG_STATE=$F/pn1m.state;$F/p1m.state" "VJ_SPEC_LONG_AT=1047744,1047936;1047744,1047936" VJ_SPEC_PROMPTS=prose1); w="1,047,000 words, four places";;
 1mq) L=("VJ_SPEC_LONG=$Q/pnq;$Q/p1q" "VJ_SPEC_LONG_STATE=$F/pn1m.state;$F/p1m.state" "VJ_SPEC_LONG_AT=1047744;1047744" VJ_SPEC_PROMPTS=prose1); w="1,047,000 words and a question, two places";; 1mn) L=("VJ_SPEC_LONG=$F/pn1m;$Q/u1;$Q/c1;$Q/u2;$Q/c2;$Q/c3" "VJ_SPEC_LONG_STATE=$(printf "$F/pn1m.state;%.0s" 1 2 3 4 5)$F/pn1m.state" "VJ_SPEC_LONG_AT=1048064;1047692;1047744;1047850;1047744;1047744" VJ_SPEC_PROMPTS=prose1); w="1,047,000 words, six more candidate places behind a novel";;
 12kq) L=("VJ_SPEC_LONG=$Q/nvq;$Q/nvc" "VJ_SPEC_LONG_STATE=${F%/far}/novel/nv12k.state;${F%/far}/novel/nv12k.state" "VJ_SPEC_LONG_AT=12480;12672" VJ_SPEC_PROMPTS=prose1); w="12,500 words of a novel without the repeated page";;
 *) echo "short, 1m, 1mq, 1mn or 12kq"; exit 2;; esac
[ -s $D/commit ] && [ -e $D/diff ] && [ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }; cmp -s $D/commit $D/start/commit || { echo "start check belongs to another build"; exit 2; }; grep -aq 'SPEC WORDS' $D/iq || { echo "this build cannot print the words"; exit 2; }
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"; if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
cmd=(env VJ_SPEC_WORDS=1 VJ_SPEC_ARMS=41 "${L[@]}" VJ_SPEC_LONG_END=${END:-280}
  VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=0 VJ_SPEC_ROTATE=0 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$(realpath $D/mod)" "$X" 192)
n=${#cmd[@]}; for ((i=0;i<n;i++)); do [ "${cmd[i]}" != "$D/iq" ] || break; done; [ $i -lt $n ]
rc=0; s=$(env -u VJ_ALLOW_GPU "${cmd[@]:1:i-1}" VJ_IQ_DENSE_P8=1 "$D/start/run" "$D/mod" 2>&1) || rc=$?; grep -E "START (PASS|FAIL|refused|plain|arm)|refused:|FATAL" <<<"$s" | cut -c1-200 || true; [ $rc = 0 ] || { echo "start check rc=$rc: nothing submitted"; exit 1; }
rc=0; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "SPEC (STACK|ARMS|LONG|PACED)|KERNEL FILES|efused|auto slots|FATAL|missing" <<<"$o" | cut -c1-300 || true; echo "dry rc=$rc"; [ $rc = 0 ] || { echo "nothing submitted"; exit 1; }
[ $K != 1mn ] || python3 -B pick.py --test || { echo "pick.py fails its own test: nothing submitted"; exit 1; }
python3 -I -B words.py --test || { echo "the reader fails its own test: nothing submitted"; exit 1; }
if [ "$N" = --cpu ]; then python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B "$P/fault_gate.py" check clrace3 "${cmd[@]}"; echo "CPU checks passed, nothing queued"; exit; fi
[ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=${VJ_LANE:-clrace3} VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Writes down which words the model produces after $w, to see whether it repeats itself there. No speed is claimed" "$N" -- "${cmd[@]}" | tail -n 5 || true
if [ $K = 1mn ]; then python3 -B pick.py "$P/${VJ_LANE:-clrace3}/work/cards/$N.log"; else python3 -I -B words.py "$P/${VJ_LANE:-clrace3}/work/cards/$N.log"; fi
