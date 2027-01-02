#!/bin/bash
# shapes.sh: production kernel against today's, every shape, one JSON and one log per shape in work/sim
cd "$(dirname "$0")/r64"; mkdir -p ../sim
for m in ${@:-3 4 5 6 7 0 1 2}; do
 systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 env SIM_WORKERS=3 SUMMARY=$PWD/../sim/m$m.json taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast $PWD/probe $PWD/old.hsaco $PWD/prod.hsaco $m 2>&1 | cut -c1-220 > ../sim/m$m.txt; done
