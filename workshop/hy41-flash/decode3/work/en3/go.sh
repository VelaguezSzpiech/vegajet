#!/bin/bash
# go.sh LOG CMD..   one simulator run through sim.sh, log here
l=$1; shift; cd /srv/dev/projects/hy41-flash/decode3/work/en3; /srv/dev/projects/hy41-flash/sim.sh timeout 1500 "$@" > $l 2>&1; echo rc=$? >> $l
