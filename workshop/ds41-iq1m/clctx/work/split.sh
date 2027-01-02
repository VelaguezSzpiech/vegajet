#!/bin/bash
# split.sh --cpu|NAME BUILD [256k|1m|both] : index scan split over three cards, three arms in one load: off, layer 20 only (idxsplit20), all four layers
# (idxsplit20+idxsplitlow). All arms with idxbatch and unionorder, so that six-row results can be compared bit for bit. One load per position.
# PROOF=l20split,idxsplit (default): all three arms. PROOF=l20split: only off and layer 20. Speed test, card.sh -p.
# Wanted: "bit for bit against the first arm: equal N/N" in arms 1 and 2, EXACT PASS in all, and the pairs for the time.
set -euo pipefail; cd "$(dirname "$0")"; b=$((0x2200000000000)); s=$((1<<56)); l=$((1<<57)); export PROOF=${PROOF:-l20split,idxsplit}
case $PROOF in l20split,idxsplit) export ARMS=3; more=1;; l20split) export ARMS=2; more=;; *) echo "PROOF: l20split,idxsplit or l20split"; exit 2;; esac
list() { printf '0x%x,0x%x' $(($1|b)) $(($1|b|s)); [[ -z $more ]] || printf ',0x%x' $(($1|b|s|l)); }
export M1=$(list 0x5f597ffe) M6=$(list 0x5f5b5ffe)
for w in 256k 1m; do [[ ${3:-both} == both || ${3:-both} == $w ]] || continue
  [[ $w == 1m ]] && p=1047920 || p=262128
  export VJ_DESC="Next words very far into a text (position $p): each card searches its own third of the index; are the numbers the same, and how much faster"
  n=$1; [[ $n == --cpu ]] || n=$1-$w; ./far.sh "$n" "$2" $p ${REPS:-5}; done
