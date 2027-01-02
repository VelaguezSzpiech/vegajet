#!/bin/bash
# chain3.sh   both probes with the copy guard, then walk12 + cause arms and down IQ3_XXS in the published simulator, side by side
cd /srv/dev/projects/hy41-flash/ffn/codepack; W=../work/rows
../../light.sh $W/probe.sh > $W/chain3-build.log 2>&1 || { echo "probe build failed"; exit 1; }
../../light.sh $W/down_probe.sh >> $W/chain3-build.log 2>&1 || { echo "down probe build failed"; exit 1; }
echo "built $(date +%T)"
$W/walk_sim.sh w2 & $W/down_sim.sh d6 /srv/dev-bulk/builds/hy41/ffn/rows/down5.bin > /dev/null & wait; echo CHAIN3 DONE
