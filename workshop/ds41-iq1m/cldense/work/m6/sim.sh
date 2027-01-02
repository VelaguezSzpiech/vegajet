#!/bin/bash
# sim.sh NAME KINDS MODES
cd "$(dirname "$0")"; n=$1; k=$2; shift 2; for m in $@; do ../lim.sh env KINDS=$k SIM_WORKERS=3 SUMMARY=$PWD/$n.$m.json /srv/dev/projects/irongate/sim/forecast $PWD/probe $PWD/oldm6.hsaco $PWD/$n.hsaco $m 2>&1 | cut -c1-200 > $n.$m.txt; done
