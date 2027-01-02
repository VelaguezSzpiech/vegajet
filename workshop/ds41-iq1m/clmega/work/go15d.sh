#!/bin/bash
# go15d.sh: mega15 with r36: 1,200 (speed; exact precheck of every arm first), then 16 (exactness)
cd /srv/dev/projects/ds41-iq1m/clmega/work
VJ_DESC="Combined one-token run: which of three faster matrix steps still pay off on top of each other, each with identical results" ./mega15.sh mega15e-p1200 1200; R=$?; echo "p1200 rc=$R"
[ $R = 0 ] || exit 1; VJ_DESC="Checks that the combined one-token selection gives exactly the same results right after a short prompt" ./mega15.sh mega15e-e16 16; echo "e16 rc=$?"
