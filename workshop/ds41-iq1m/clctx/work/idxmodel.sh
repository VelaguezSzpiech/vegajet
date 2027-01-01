#!/bin/bash
# idxmodel.sh --cpu|NAME BUILD [FAR] [REPS]: switch idxscan off and on in turn (csarows on in both arms), whole model, one load, one to six rows, real text at 1,200 words and then far positions
# (KV and index filled with repeated real rows: speed and bit equality of the arms, no statement about the answers). All long-context switches on in BOTH arms.
# Reading rules, fixed before the run: python3 idxmodel_read.py cards/NAME.log
set -euo pipefail; cd "$(dirname "$0")"; A=$((1<<49|1<<45|1<<53|7<<56)); N=$((1<<54)); [[ $2 == idx2 ]] && N=$((1<<63)); a=$((0x5f597ffe|A)); b=$((0x5f5b5ffe|A))
export M1=$(printf '0x%x,0x%x' $a $((a|N))) M6=$(printf '0x%x,0x%x' $b $((b|N))) ARMS=2 VJ_BATCH=0; x=
for m in 2 3 4 5; do x+=" VJ_IQ_SWEEP_OPTS_M$m=$M6"; done
export EXTRA="$x VJ_IQ_EXPERT_ORDER=1 VJ_IQ_SWEEP_M=1,2,3,4,5,6 VJ_IQ_EXACT=0 VJ_IQ_SWEEP_SINGLE=0 VJ_IQ_PICKS=0 VJ_IQ_WALK=0 VJ_STEP_TIMELINE=0"
export VJ_DESC="${VJ_DESC:-Whole model: faster search in very long texts for 1 to 6 words at once, off and on in turn, same bits demanded}"
# Module gate of the loader over every module of the build. Only modules without an entry in the gate list are let through here: --dry refuses them if this run opens them.
g=$("b/$2/gate" "b/$2/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") modules pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail; not in the list: $(grep -c 'not listed' <<<"$g") kernels"
if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
python3 tidy/tests/address_halves_check.py b/$2/mod/*idx_scan*.hsaco || { echo "MODULE GATE: refused, faulty idx_scan (memory fault idx1a): idx2 and idx3 must not run with idxscan"; exit 1; }
exec ./far.sh "$1" "$2" "${3:-1047920}" "${4:-8}"
