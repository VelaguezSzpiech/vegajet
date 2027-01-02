#!/bin/bash
# look.sh --cpu | NAME ROUTE... : trace of whole drafted steps, 1 to 6 rows, behind 1,047,744 words with the default of --spec. Kind: trace. No speed claim, no before/after.
# One load, two texts: pn1m (built state, tail is a novel) first, then p1m (real tail on a built state). Each: plain, drafts without stamps, the same steps again WITH stamps, the same steps without stamps. All with the gaps between two looks at the flag of card 1. ROUTE for card.sh by the coordinator, e.g. -m "trace: ...".
# Rules fixed on 26 Dec before any run: read.py (ranking) and look.py (why the host sees the flag late, and whether that sits on the 144 Hz grid of the screen).
# Cost of the counter: a look 32 ns, opening and closing 40 waits 1.2 us a step, and about 1.8 ms a step for two reads of /proc/interrupts outside the clock, in all drafted passes. So this run gives no speed figure.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; D=${BUILD:-$T/look2}; F=$T/longctx/far; N=${1:---cpu}; shift || true
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; O=$T/steptrace; mkdir -p $O
for v in VJ_SPEC_FIXED VJ_SPEC_LOOK VJ_IQ_CACHE_SLOTS VJ_IQ_CACHE_SPLIT VJ_IQ_DENSE_P8 VJ_SPEC_STACK VJ_SPEC_SLOTS VJ_SPEC_OPT_M1 VJ_SPEC_OPT_M6; do [ -z "${!v+x}" ] || { echo "$v is set in this shell: the trace is of the default"; exit 2; }; done
[ -s $D/commit ] && [ ! -s $D/diff ] || { echo "the build is not from a commit"; exit 2; }
[ $(df --output=avail -BG $O | tail -1 | tr -dc 0-9) -ge 41 ] || { echo "under 41 GB free on dev-bulk: the trace needs up to 0.5 GB"; exit 2; }
g=$("$D/gate" "$D/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail"; if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
TF=$O/$([ "$N" = --cpu ] && echo cpu || echo "$N").tsv; [ "$N" = --cpu ] || [ ! -e "$TF" ] || { echo "$TF exists"; exit 2; }
cmd=(env VJ_STEP_TIMELINE=1 VJ_STEP_TRACE_FILE=$TF VJ_STEP_TRACE_TURNS=2 VJ_SPEC_FIXED=2,3 VJ_SPEC_LOOK=1 VJ_SPEC_ARMS=41,41,41 "VJ_SPEC_LONG=$F/pn1m;$F/p1m" "VJ_SPEC_LONG_STATE=$F/pn1m.state;$F/p1m.state" "VJ_SPEC_LONG_AT=1047744;1047744" VJ_SPEC_LONG_END=${END:-280} VJ_SPEC_PROMPTS=prose1
  VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=0 VJ_SPEC_ROTATE=0 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$D/iq" --no-fallback --spec "$M" "$P/dsdense/work/qual6/place/S315_draft240GiB.place" "$(realpath $D/mod)" "$P/accept/work/prompts_c2_staging.txt" ${WORDS:-192})
cmp -s $D/commit $D/start/commit || { echo "start check belongs to another build"; exit 2; }
n=${#cmd[@]}; for ((i=0;i<n;i++)); do [ "${cmd[i]}" != "$D/iq" ] || break; done; [ $i -lt $n ]
rc=0; s=$(env -u VJ_ALLOW_GPU "${cmd[@]:1:i-1}" VJ_IQ_DENSE_P8=1 "$D/start/run" "$D/mod" 2>&1) || rc=$?; grep -E "START (PASS|FAIL|refused|plain|arm)|refused:|FATAL" <<<"$s" | cut -c1-200 || true; [ $rc = 0 ] || { echo "start check rc=$rc: nothing submitted"; exit 1; }
rc=0; o=$(env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${cmd[@]}" 2>&1) || rc=$?; grep -E "SPEC (STACK|TRACE|ARMS|LONG|FIXED|LOOK)|KERNEL FILES|efused|auto slots|two sizes|FATAL|missing" <<<"$o" | cut -c1-420 || true; echo "dry rc=$rc"; [ $rc = 0 ] || { echo "nothing submitted"; exit 1; }
grep -q "SPEC TRACE wanted" <<<"$o" && grep -q "SPEC FIXED wanted" <<<"$o" && grep -q "SPEC LOOK wanted" <<<"$o" || { echo "this build has no step trace, fixed steps or look counter: nothing submitted"; exit 1; }
python3 -I read.py --test && python3 -I look.py --test || { echo "the reader fails its own test: nothing submitted"; exit 1; }
if [ "$N" = --cpu ]; then python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B "$P/fault_gate.py" check clprefill "${cmd[@]}"; echo "CPU checks passed, nothing queued"; exit; fi
[ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=${VJ_LANE:-clprefill} VJ_BATCH=0 "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Finds out why the main program sometimes notices a finished card about a millisecond late, and records what the cards do in every step behind a very long stored text. No speed is claimed" "$N" -- "${cmd[@]}" | tail -n 5 || true
python3 -I read.py "$P/${VJ_LANE:-clprefill}/work/cards/$N.log" "$TF"
python3 -I look.py "$P/${VJ_LANE:-clprefill}/work/cards/$N.log" "$TF"
