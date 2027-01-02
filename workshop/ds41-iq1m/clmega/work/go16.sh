#!/bin/bash
# go16.sh: after modules and CPU tests: dry check, speed run at 1,200, exactness at 16, trace of both widths
cd /srv/dev/projects/ds41-iq1m/clmega/work
until grep -q "tests rc" ct38.log 2>/dev/null && grep -q "build rc" b38.log; do sleep 3; done; grep -q "build rc=0" b38.log || exit 1
grep -q "mod rc=0" mod16.log && ! grep -v "^m6_step\|Aborted" ct38.log | grep -qE "FAIL|rc=[1-9]" && ! grep -qE "FAIL|rc=[1-9]" ct38b.log && [ $(grep -o "rc=0" ct38b.log | wc -l) = 5 ] || { echo "stop: kernels or CPU tests failed"; exit 1; }
cp b/r38/commit mega16.commit
./mega16.sh --cpu 1200 && ./mega16.sh --cpu 16 || { echo "stop: dry check failed"; exit 1; }
VJ_DESC="Decides whether three six-row kernels and a new one-row attention kernel shorten the whole step, base and new alternating" ./mega16.sh mega16-p1200 1200; r=$?; echo "p1200 rc=$r"; [ $r = 0 ] || exit 1
VJ_DESC="Checks that the new kernels give the same bits at the short context length of 16 tokens" ./mega16.sh mega16-e16 16; r=$?; echo "e16 rc=$r"; [ $r = 0 ] || exit 1
VJ_DESC="Records where the time of a one-row and a six-row step goes, to update the list of the largest parts" ./mega16.sh mega16-trace 1200 trace; echo "trace rc=$?"
