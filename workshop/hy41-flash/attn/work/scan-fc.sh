#!/bin/bash
# scan-fc.sh: forecasts old against new, one after the other (private simulator with all groups alive; see NOTES.md)
cd /srv/dev/projects/hy41-flash/attn/work
r() { n=$1; shift; timeout 500 ./scan.sh sim $n "$@" > scan-fc-$n.log 2>&1; echo "== $n $*"; grep "last choice\|vj_hy41\|MEET\|rror\|FAIL" scan-fc-$n.log | cut -c1-120; }
r a200 OWN=50000 SPREAD=70
r b1m45 OWN=262143 SPREAD=45
r c1m78 OWN=262143 SPREAD=30
r d1mbin OWN=262143 KEYS=3
r e200f OWN=50000 SPREAD=70 SIM_PAR='{"fetch": 545}'
