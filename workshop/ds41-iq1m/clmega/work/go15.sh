#!/bin/bash
# go15.sh: mega15 at 1,200 (speed), then at 16 (exactness)
cd /srv/dev/projects/ds41-iq1m/clmega/work
VJ_DESC="Combined one-token run: which of three faster matrix steps still pay off on top of each other, each with identical results" ./mega15.sh mega15-p1200 1200; echo "p1200 rc=$?"
VJ_DESC="Checks that the combined one-token selection gives exactly the same results right after a short prompt" ./mega15.sh mega15-e16 16; echo "e16 rc=$?"
