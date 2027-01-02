#!/bin/bash
# go17.sh: dry checks, speed run at 1,200, exactness at 16, trace of both widths (build b/r39, kernels mod/m17)
cd /srv/dev/projects/ds41-iq1m/clmega/work
./mega17.sh --cpu 1200 && ./mega17.sh --cpu 16 || { echo "stop: dry check failed"; exit 1; }
VJ_DESC="Decides whether three six-row kernels shorten the whole step, base and new alternating" ./mega17.sh mega17-p1200 1200; r=$?; echo "p1200 rc=$r"; [ $r = 0 ] || exit 1
VJ_DESC="Checks that the new kernels give the same bits at the short context length of 16 tokens" ./mega17.sh mega17-e16 16; r=$?; echo "e16 rc=$r"; [ $r = 0 ] || exit 1
VJ_DESC="Records where the time of a one-row and a six-row step goes, to update the list of the largest parts" ./mega17.sh mega17-trace 1200 trace; echo "trace rc=$?"
