#!/bin/bash
# rec1m.sh --cpu | NAME ROUTE... : ONLY AFTER A PASS of the draft test and only by a new order (PLAN.md sections 8a and 14). One load: our IQ1_S writes 192 words at four places near 1,048,000 words, with drafts and today's default;
# kept are the rows the draft gets and the 64 best next words. Old and new draft are then compared on the CPU (fit.py later). AT_N, AT_P: places of pn1m and p1m; EXTRA=NAME:AT = a clean novel place of clrace3's words1mn, behind the state pn1m.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; D=${BUILD:-$T/rec3}; F=$T/longctx/far; Q=/srv/dev-bulk/builds/ds41-iq1m-clrace3/wordtexts; N=${1:---cpu}; shift || true
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; O=/srv/dev-bulk/datasets/draft-texts/rec1m; mkdir -p $O
for v in VJ_SPEC_FIXED VJ_SPEC_LOOK VJ_IQ_CACHE_SLOTS VJ_IQ_CACHE_SPLIT VJ_IQ_DENSE_P8 VJ_SPEC_STACK VJ_SPEC_SLOTS VJ_SPEC_OPT_M1 VJ_SPEC_OPT_M6 VJ_SPEC_SAMETEXT VJ_SPEC_PACED; do [ -z "${!v+x}" ] || { echo "$v is set in this shell: the recording is of the default"; exit 2; }; done
[ -s $D/commit ] && [ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }; cmp -s $D/commit $D/start/commit || { echo "start check belongs to another build"; exit 2; }
sha256sum -c --quiet PLAN.sha256 || { echo "plan changed"; exit 2; }; free=$(df --output=avail -BM $O | tail -1 | tr -dc 0-9); [ $free -ge 40200 ] || { echo "$free MB free on dev-bulk: 40 GB must stay"; exit 2; }
if [ "$N" != --cpu ]; then grep -q '"passed": true' /srv/dev-bulk/datasets/draft-texts/runs/final.json 2>/dev/null || { echo "no passed draft test: not submitted"; exit 2; }; [ -n "${EXTRA:-}" ] || { echo "EXTRA=NAME:AT missing (fourth place)"; exit 2; }; fi
L="$F/pn1m;$F/p1m"; S="$F/pn1m.state;$F/p1m.state"; A="1047744;1047744,1047936"; K=3
if [ -n "${EXTRA:-}" ]; then e=${EXTRA%%:*}; [ $e = pn1m ] && x=$F/pn1m || x=$Q/$e; [ -s $x.ids ] || { echo "no text $x.ids"; exit 2; }; L="$x;$L"; S="$F/pn1m.state;$S"; A="${EXTRA#*:};$A"; K=4; fi
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"; if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
cmd=(env VJ_SPEC_RECORD=$O VJ_SPEC_ARMS=41 "VJ_SPEC_LONG=$L" "VJ_SPEC_LONG_STATE=$S" "VJ_SPEC_LONG_AT=$A" VJ_SPEC_PROMPTS=prose1 VJ_SPEC_LONG_END=${END:-270}
  VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=0 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=0 VJ_SPEC_ROTATE=0 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$(realpath $D/mod)" "$P/accept/work/prompts_c2_staging.txt" 192)
n=${#cmd[@]}; for ((i=0;i<n;i++)); do [ "${cmd[i]}" != "$D/iq" ] || break; done; [ $i -lt $n ]
rc=0; s=$(env -u VJ_ALLOW_GPU "${cmd[@]:1:i-1}" "$D/start/run" "$D/mod" 2>&1) || rc=$?; grep -E "START (PASS|FAIL|refused|plain|arm)|refused:|FATAL" <<<"$s" | cut -c1-200 || true; [ $rc = 0 ] || { echo "start check rc=$rc: nothing submitted"; exit 1; }
rc=0; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "SPEC (STACK|RECORD|ARMS)|KERNEL FILES|efused|auto slots|two sizes|FATAL|missing" <<<"$o" | cut -c1-300 || true; echo "dry rc=$rc"; [ $rc = 0 ] || { echo "nothing submitted"; exit 1; }
grep -q "SPEC RECORD $K texts" <<<"$o" || { echo "this build cannot record: nothing submitted"; exit 1; }
if [ "$N" = --cpu ]; then python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B "$P/fault_gate.py" check clprefill "${cmd[@]}"; echo "CPU checks passed, nothing queued"; exit; fi
[ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=${VJ_LANE:-clprefill} VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Lets the main model write 192 words at four places near 1,048,000 words and stores what the draft model sees, to test whether the trained draft also helps there. No speed is claimed" "$N" -- "${cmd[@]}" | tail -n 5 || true
grep -aE "RECORD (no time|FAILED|repeats)|MEASURED RECORD|rc=" "$P/${VJ_LANE:-clprefill}/work/cards/$N.log" | cut -c1-160; du -sm $O
