#!/bin/bash
# r2.sh --cpu | NAME ROUTE... : R2 = a check of the DEFAULT of --spec behind 1,047,744 words (a real tail on a built state): slots, split and matrices are NOT named. No speed claim, no before/after.
# Gate kind: exact ("the same steps give the same bits, drafts change words only at near ties, memory holds"). It is no level run: VJ_SPEC_PROBE=1 costs host time inside the plain passes. ROUTE for card.sh by the coordinator, e.g. -m "exact: ...".
# plain, plain again, drafts, drafts, plain again. Replays (VJ_SPEC_TIE_CHECK=1) are compared step by step by the probe. Rules, fixed on 26 Dec before any run: r2_read.py.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; D=${BUILD:-/srv/dev-bulk/builds/ds41-iq1m-clrace3/stack1g}; F=${FAR:-/srv/dev-bulk/builds/ds41-iq1m-clprefill/longctx/far/p1m}; N=${1:---cpu}; shift || true
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
for v in VJ_IQ_CACHE_SLOTS VJ_IQ_CACHE_SPLIT VJ_IQ_DENSE_P8 VJ_SPEC_STACK VJ_SPEC_SLOTS VJ_SPEC_OPT_M1 VJ_SPEC_OPT_M6; do [ -z "${!v+x}" ] || { echo "$v is set in this shell: R2 tests the default"; exit 2; }; done
[ -s $D/commit ] && [ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"; if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
cmd=(env VJ_SPEC_PROBE=1 VJ_SPEC_TIE_CHECK=1 VJ_SPEC_ARMS=46,41,41,46 VJ_SPEC_LONG=$F VJ_SPEC_LONG_STATE=$F.state VJ_SPEC_LONG_AT=1047744 VJ_SPEC_LONG_END=${END:-280} VJ_SPEC_PROMPTS=prose1
  VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_ROTATE=0 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$(realpath $D/mod)" "$P/accept/work/prompts_c2_staging.txt" ${WORDS:-192})
cmp -s $D/commit $D/start/commit || { echo "start check belongs to another build"; exit 2; }
n=${#cmd[@]}; for ((i=0;i<n;i++)); do [ "${cmd[i]}" != "$D/iq" ] || break; done; [ $i -lt $n ]
# The start check is a program of its own and does not know the default: it gets the matrices of the default by name.
rc=0; s=$(env -u VJ_ALLOW_GPU "${cmd[@]:1:i-1}" VJ_IQ_DENSE_P8=1 "$D/start/run" "$D/mod" 2>&1) || rc=$?; grep -E "START (PASS|FAIL|refused|plain|arm)|refused:|FATAL" <<<"$s" | cut -c1-200 || true; [ $rc = 0 ] || { echo "start check rc=$rc: nothing submitted"; exit 1; }
rc=0; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "SPEC STACK|KERNEL FILES|SPEC (ARMS|LONG)|efused|auto slots|two sizes|FATAL|missing" <<<"$o" | cut -c1-420 || true; echo "dry rc=$rc"; [ $rc = 0 ] || { echo "nothing submitted"; exit 1; }
python3 -I r2_read.py start <<<"$o" || { echo "the default is not what R2 is about: nothing submitted"; exit 1; }
if [ "$N" = --cpu ]; then python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B "$P/fault_gate.py" check clrace3 "${cmd[@]}"; echo "CPU checks passed, nothing queued"; exit; fi
[ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=${VJ_LANE:-clrace3} VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Checks the new default settings of writing with the draft model behind a very long stored state: enough card memory, equal steps give equal bits. No speed is claimed" "$N" -- "${cmd[@]}" | tail -n 5 || true
python3 -I r2_read.py "$P/${VJ_LANE:-clrace3}/work/cards/$N.log"
