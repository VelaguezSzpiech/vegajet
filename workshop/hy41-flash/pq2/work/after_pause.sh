#!/bin/bash
# Rebuild, plan checks, simulation of the overlap probe; stops at the first failure
cd "$(dirname "$0")"; set -e
timeout 3000 ./build_overlap.sh > build_overlap.log 2>&1; cp build_overlap.log overlap-plan.log; grep PASS overlap-plan.log | tail -2
timeout 3000 ./sim_overlap.sh; grep -v manifest overlap-sim.log | cut -c1-200; grep '"model"' overlap-sim.json; tail -1 overlap-sim.log | grep -q '^rc=0$'; grep -q "PASS overlap probe" overlap-sim.log
echo "ALL DONE $(date)"
