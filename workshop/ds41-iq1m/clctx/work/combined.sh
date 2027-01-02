#!/bin/bash
# combined.sh --cpu|NAME BUILD : the staging build with ALL long-context switches together, on against off, in one load. Exactness and running decode, NO speed credit.
# Needs LANE=... of the lane that owns the combined run (kind "exact"). clctx may not run "exact", and longchain, l20split and idxsplit have used their two proof runs each.
# Positions 262,128 and 1,047,920, one and six rows; EXPERTS summed by id (VJ_IQ_EXPERT_ORDER=1, as the draft loop does) in every arm.
# Arms, one row : 0 = no long switch,          1 = idxbatch + unionorder + idxsplit20 + idxsplitlow + longchain
#       six rows: 0 = only unionorder (without it six rows do not repeat themselves: 0/4 in far3, far4, union1, so there is no bit reference), 1 = the same all-on set
# Reading rules, fixed before the run: python3 combined_read.py cards/NAME.log
set -euo pipefail; cd "$(dirname "$0")"; U=$((1<<45)); A=$((1<<49|1<<45|7<<56))
export M1=$(printf '0x%x,0x%x' $((0x5f597ffe)) $((0x5f597ffe|A))) M6=$(printf '0x%x,0x%x' $((0x5f5b5ffe|U)) $((0x5f5b5ffe|A))) ARMS=2 VJ_BATCH=0 EXTRA="VJ_IQ_EXPERT_ORDER=1"
export VJ_DESC="All new switches for long texts together, on against off, at 262,000 and 1,048,000 words: are the numbers the same, and how fast does it write on"
[[ $1 == --cpu ]] || : "${LANE:?name the lane that owns the combined run}"
PROOF= VJ_WHY="exact: combined staging build, all long-context switches on against off, bit equality and running decode, no speed credit" ./far.sh "$1" "$2" "${FAR:-262128,1047920}" "${REPS:-5}"
