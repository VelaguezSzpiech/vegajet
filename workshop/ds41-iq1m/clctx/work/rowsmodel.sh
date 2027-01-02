#!/bin/bash
# rowsmodel.sh --cpu|NAME BUILD [FAR] [REPS]: switch csarows off and on in turn, whole model, one load, one to six rows, real text at 1,200 words and then far positions
# (KV and index filled with repeated real rows: speed and bit equality of the arms, no statement about the answers). All long-context switches on in BOTH arms.
# Reading rules, fixed before the run: python3 rowsmodel_read.py cards/NAME.log
set -euo pipefail; cd "$(dirname "$0")"; A=$((1<<49|1<<45|7<<56)); N=$((1<<53)); a=$((0x5f597ffe|A)); b=$((0x5f5b5ffe|A))
export M1=$(printf '0x%x,0x%x' $a $((a|N))) M6=$(printf '0x%x,0x%x' $b $((b|N))) ARMS=2 VJ_BATCH=0; x=
for m in 2 3 4 5; do x+=" VJ_IQ_SWEEP_OPTS_M$m=$M6"; done
export EXTRA="$x VJ_IQ_EXPERT_ORDER=1 VJ_IQ_SWEEP_M=1,2,3,4,5,6 VJ_IQ_EXACT=0 VJ_IQ_SWEEP_SINGLE=0 VJ_IQ_PICKS=1 VJ_IQ_WALK=0 VJ_STEP_TIMELINE=0"
export VJ_DESC="${VJ_DESC:-Whole model: faster attention for 2 to 6 words at once, off and on in turn, short and very long context, same bits demanded}"
# Module gate of the loader over every module of the build. Only modules without an entry in the gate list are let through here: --dry refuses them if this run opens them.
g=$("b/$2/gate" "b/$2/mod/"*.hsaco 2>&1 || true); echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") modules pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail; not in the list: $(grep -c 'not listed' <<<"$g") kernels"
if grep FATAL <<<"$g" | grep -v 'not listed'; then echo "MODULE GATE: refused"; exit 1; fi
exec ./far.sh "$1" "$2" "${3:-1047920}" "${4:-8}"
