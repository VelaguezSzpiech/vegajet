#!/bin/bash
# rec.sh 2..5 --cpu | 2..5 NAME ROUTE... : recording for the 20,000-word test (PLAN.md). Our IQ1_S writes 448 words behind each of the beginnings of the load, less if the text begins to repeat itself or ends, with drafts and today's default; kept are the rows the draft model gets and
# the 64 best next words of every row. No speed figure, no comparison: whole word rows go to the host. What finds no time is named (RECORD no time) and stays out. ROUTE for card.sh by the coordinator.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; D=${BUILD:-$T/rec2}; L=${1:?2 to 5}; N=${2:---cpu}; shift; shift || true
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; O=/srv/dev-bulk/datasets/draft-texts/rec; mkdir -p $O
[[ $L = [2-5] ]] || { echo "load 2 to 5"; exit 2; }
for v in VJ_SPEC_FIXED VJ_SPEC_LOOK VJ_IQ_CACHE_SLOTS VJ_IQ_CACHE_SPLIT VJ_IQ_DENSE_P8 VJ_SPEC_STACK VJ_SPEC_SLOTS VJ_SPEC_OPT_M1 VJ_SPEC_OPT_M6 VJ_SPEC_SAMETEXT VJ_SPEC_PACED VJ_SPEC_LONG; do [ -z "${!v+x}" ] || { echo "$v is set in this shell: the recording is of the default"; exit 2; }; done
[ -s $D/commit ] && [ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }
sha256sum -c --quiet PLAN.sha256 && sha256sum -c --quiet texts.sha256 || { echo "plan or texts changed"; exit 2; }
free=$(df --output=avail -BM $O | tail -1 | tr -dc 0-9); have=$(du -sm $O | cut -f1); [ $free -ge 43200 ] || { echo "$free MB free on dev-bulk: 40 GB must stay, with 3 GB of room"; exit 2; }; [ $have -le 1000 ] || { echo "$have MB recorded already: with this load over 1.2 GB"; exit 2; }
names=$(python3 -I -c "import json;print(','.join(o['name'] for o in json.load(open('$PWD/texts.json')) if o['load']==$L))"); [ "${names:+x}" = x ]; K=$(tr ',' '\n' <<<"$names" | wc -l)
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"; if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
cmd=(env VJ_SPEC_RECORD=$O VJ_SPEC_ARMS=41 VJ_SPEC_PROMPTS=$names VJ_SPEC_LONG_END=${END:-284}
  VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=0 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=0 VJ_SPEC_ROTATE=0 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$(realpath $D/mod)" "$PWD/prompts.txt" 448)
cmp -s $D/commit $D/start/commit || { echo "start check belongs to another build"; exit 2; }
n=${#cmd[@]}; for ((i=0;i<n;i++)); do [ "${cmd[i]}" != "$D/iq" ] || break; done; [ $i -lt $n ]
rc=0; s=$(env -u VJ_ALLOW_GPU "${cmd[@]:1:i-1}" "$D/start/run" "$D/mod" 2>&1) || rc=$?; grep -E "START (PASS|FAIL|refused|plain|arm)|refused:|FATAL" <<<"$s" | cut -c1-200 || true; [ $rc = 0 ] || { echo "start check rc=$rc: nothing submitted"; exit 1; }
rc=0; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "SPEC (STACK|RECORD|ARMS)|KERNEL FILES|efused|auto slots|two sizes|FATAL|missing" <<<"$o" | cut -c1-300 || true; echo "dry rc=$rc"; [ $rc = 0 ] || { echo "nothing submitted"; exit 1; }
grep -q "SPEC RECORD $K texts" <<<"$o" || { echo "this build cannot record: nothing submitted"; exit 1; }
if [ "$N" = --cpu ]; then python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B "$P/fault_gate.py" check clprefill "${cmd[@]}"; echo "CPU checks passed, nothing queued"; exit; fi
[ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=${VJ_LANE:-clprefill} VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Lets the main model write $K short texts and stores what the draft model sees while they are written, to test whether the draft model can be improved. No speed is claimed" "$N" -- "${cmd[@]}" | tail -n 5 || true
grep -aE "RECORD (no time|FAILED|repeats)|MEASURED RECORD|rc=" "$P/${VJ_LANE:-clprefill}/work/cards/$N.log" | cut -c1-160; du -sm $O
