#!/bin/bash
# One-card probe of clstate; the whole-step run follows only if the probe is bit-equal.
R=/srv/dev/projects/ds41-iq1m; cd $R
export VJ_LANE=clstate
./card.sh -d "Checks that the smaller helper programs between attention and experts give identical numbers on one card, and how much faster each one is" -c 2 -t 100 stp4 -- $R/clstate/work/probe/stp $R/clstate/work/probe/mod | tail -5
L=clstate/work/cards/stp4.log; grep -q '^stp PASS' $L && ! grep -q DIFF $L || { echo "probe not equal or failed: whole step not submitted"; exit 1; }
export VJ_DESC="Compares eight settings of the new small helper programs in whole answer steps at 16 and 1200 tokens of context: speed and identical results"
exec main/work/overnight/submit.sh clstate s16_1200b run.sh w2 s16_1200b 16,1200 1,6 15 VJ_FLOW_ARMS=8 VJ_IQ_SWEEP_REST_MS=80 VJ_IQ_SWEEP_OPTS=none,nofence,mix,posty,prep,routerx,mix+posty+prep+routerx,nofence+mix+posty+prep+routerx+idxpar
