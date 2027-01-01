#!/bin/bash
# chain-few1b.sh BUILDLOG   check on the CPU (chain-few1.sh), then the loop and the card run few1
cd /srv/dev/projects/hy41-flash/draft2/work; ./chain-few1.sh $1 || exit 9
grep -qE 'FAIL|DIFFERENT' few1-check.log && { echo "check log not clean"; exit 9; }
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -n 1 | cut -c1-300; }
l DROP "copy1 stopped by the heat limit after the first drafted case: too much work without a rest; the list and @copy are measured in few1"
l RANK "Engram+head+layer0" 2238 840 "still one launch per row in the pass over 4 rows; the largest part that needs no new arithmetic"
l LOOKUP "full1 parts at k = 4, decode3 rk bits logs, listsim, rmk simulations"
l PROVE hy41-draft2-few; l CPU hy41-draft2-few; exec ./few1-run.sh few1
