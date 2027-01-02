#!/bin/bash
# go15t.sh: after the exactness run at 16, launch times of all four arms at 1,200
cd /srv/dev/projects/ds41-iq1m/clmega/work
while systemctl --user is-active -q clmega-go15e; do sleep 5; done
grep -q "^e16 rc=0" go15d.log || { echo "e16 not passed"; exit 1; }
VJ_DESC="Records where the time of one step goes with the new matrix copy, to update the list of the largest parts" ./mega15.sh mega15e-trace 1200 trace; echo "trace rc=$?"
