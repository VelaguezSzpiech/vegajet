#!/bin/bash
# s2-chain.sh: all CPU steps of S2 one after the other, each in its slot
cd /srv/dev/projects/hy41-flash/attn/work
../../heavy.sh ./s2.sh engine > s2-engine.log 2>&1 || { echo ENGINE FAILED; exit 1; }
../../light.sh ./s2.sh pack > s2-pack.log 2>&1 || { echo PACK FAILED; exit 1; }
../../light.sh ./s2.sh probe > s2-probe.log 2>&1 || { echo PROBE FAILED; exit 1; }
../../sim.sh ./s2.sh sim 14 > s2-sim14.log 2>&1 & ../../sim.sh ./s2.sh sim 1200 > s2-sim1200.log 2>&1 &
../../heavy.sh ./s2.sh lists > s2-lists.log 2>&1; echo "lists rc=$?"; wait; echo CHAIN DONE
