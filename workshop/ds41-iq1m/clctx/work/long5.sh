#!/bin/bash
# long5.sh --cpu|NAME BUILD [256k|1m] [one|both] : longchain (bit 58) off and on in one load, everything else equal. Speed test under proof longchain.
# 256k (default): one row, idxbatch + unionorder in both arms (one row does not split there). both: also six rows. 1m: with idxsplit (56, 57) in both arms, because
# without it layer 20 stays outside the chain. Wanted: "LONG_CHAIN ran layers=8 rows=1 pos=...", equal N/N against the first arm, EXACT PASS, no "LONG_CHAIN stopped".
# Refuted: less than 1,000 us saved per one-row step at 262,128.
set -euo pipefail; cd "$(dirname "$0")"; w=${3:-256k}; b=$((0x2200000000000)); L=$((1<<58)); [[ $w == 256k ]] && p=262128 || { p=1047920; b=$((b|3<<56)); }
export PROOF=${PROOF-longchain} ARMS=2 VJ_BATCH=0
list() { printf '0x%x,0x%x' $(($1|b)) $(($1|b|L)); }
export M1=$(list 0x5f597ffe) M6=$(list 0x5f5b5ffe) ROWS_M=1; [[ ${4:-one} == both ]] && ROWS_M=1,6
# one row: experts summed by id, so that an expert in RAM does not change the last bits (else the first step after the fill differs)
O=; [[ $ROWS_M == 1 ]] && O="VJ_IQ_EXPERT_ORDER=1"
export EXTRA="VJ_IQ_SWEEP_M=$ROWS_M $O" VJ_DESC="Next word very far into a text (position $p): the search in the index waits in the cards' queues, not for the PC; are the numbers the same, and how much faster"
n=$1; [[ $n == --cpu ]] || n=$1-$w; ./far.sh "$n" "$2" $p "${REPS:-9}"
