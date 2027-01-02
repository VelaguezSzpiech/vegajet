#!/bin/bash
# sim.sh LOG PROGRAM ARGS... : one simulation of lane pq in the shared slots, 4 workers; the time limit starts with the simulation, not in the queue
# HV=1: heavy.sh slot 2, at most 10 minutes, for the FFN probe (needs over 700 MiB)
W=sim.sh; [ -z "$HV" ] || { W=heavy.sh; T=590; }
l=$1; shift; cd /srv/dev/projects/hy41-flash/pq/work && SIM_WORKERS=4 /srv/dev/projects/hy41-flash/$W timeout ${T:-1500} /srv/dev/projects/irongate/sim/forecast "$@" > $l 2>&1; echo "rc=$?" >> $l
