#!/bin/bash
# bset.sh   stage B on the CPU with real weights: r3 as base, +half, +screen, both; short and long
cd /srv/dev/projects/hy41-flash/draft2/work; A=best6+s4+normf+normv+lines+hshare+headp+pickpar+r3
./realstep.sh screen > realstep/screen.log 2>&1 || { echo screen failed; exit 1; }
for c in short long; do for x in "" +half +half+screen; do n=${c}_r3${x//+/_}; ./realstep.sh run $c $A$x $n --steps 2; echo "$n rc=$?"; tail -n 2 realstep/$n.log; done; done; echo BSETDONE
