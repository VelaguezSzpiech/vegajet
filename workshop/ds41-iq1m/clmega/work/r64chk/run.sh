#!/bin/bash
# run.sh: old kernel against the r64 kernel of mod/m15 (the file that goes to the cards), real weights, all seven shapes that r64 replaces, published simulator
cd "$(dirname "$0")"; : > all.txt
for m in ${@:-0 1 2 4 5 6}; do systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 env SIM_WORKERS=3 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast $PWD/probe $PWD/old.hsaco $PWD/new.hsaco $m >> all.txt 2>&1; echo "mode $m rc=$?" >> all.txt; done; echo finished >> all.txt
