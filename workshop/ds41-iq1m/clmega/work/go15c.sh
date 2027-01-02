#!/bin/bash
# go15c.sh: waits for the exactness run at 16, then mega15 at 1,200 under a new name
cd /srv/dev/projects/ds41-iq1m/clmega/work
while systemctl --user is-active -q clmega-go15b; do sleep 5; done
grep -q "^e16 rc=0" go15.log || { echo "e16 not passed"; exit 1; }
VJ_DESC="Combined one-token run: which of three faster matrix steps still pay off on top of each other, each with identical results" ./mega15.sh mega15b-p1200 1200; echo "p1200 rc=$?"
