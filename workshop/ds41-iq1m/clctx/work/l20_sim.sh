#!/bin/bash
# forecasts for proofs/l20split: today's kernels (oldscan of a third, oldradix over all keys, one row) and the new ones (six rows and one row of a third)
cd "$(dirname "$0")"; mkdir -p sim; while read -r n a; do [ -s sim/$n.json ] || SUMMARY=$PWD/sim/$n.json nice taskset -c 0-8,12-20 /srv/dev/projects/irongate/sim/forecast tmp/l20 mod/u1 $a > sim/$n.log 2>&1; echo "$n rc=$?"; done <<L
newscan6 scan 349440 6 1
oldscan oldscan 349440 1 1
newradix6 radix 349440 6 2
oldradix oldradix 1048000 1 2
newscan1 scan 349440 1 1
newradix1 radix 349440 1 2
lowbase scan 524000 2 1
lownew scan 174816 6 1
src_radix6 radix 174816 6 1
src1_radix radix 174816 1 1
src256_radix6 radix 131072 6 1
L
