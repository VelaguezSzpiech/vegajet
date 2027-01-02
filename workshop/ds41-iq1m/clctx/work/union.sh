#!/bin/bash
# union.sh --cpu|NAME BUILD : six-row repeats with the old and the fixed order of the union (switch unionorder, bit 45), at 16,000 and 262,128.
# Expected: SELF m=6 arm=1 first=1 at both, arm=0 first=0; time from the pairs. The one-row arms differ in nothing that runs.
cd "$(dirname "$0")"; m1=0x200005f597ffe; m6=0x200005f5b5ffe; u=0x200000000000 # both arms with idxbatch
export M1=$m1,$(printf 0x%x $((m1|u))) M6=$m6,$(printf 0x%x $((m6|u))) VJ_DESC="Six words per step far into a text: does a fixed order of the found rows make every repeat give exactly the same numbers"
export VJ_WHY="trace: are six-row repeats equal bit for bit with a fixed union order at 16K and 256K, and what does it cost, no speed claim"
exec ./far.sh "$1" "${2:-long3}" 16000,262128 5
