#!/bin/bash
# chain2.sh   down IQ3_XXS and gate/up in the simulator
cd /srv/dev/projects/hy41-flash/ffn/work/rows; O=/srv/dev-bulk/builds/hy41/ffn/rows
./down_sim.sh d5 $O/down5.bin; MODS=$O/guc ./gu_sim.sh g8 $O/gu{36,24,10,17,3}.bin; echo CHAIN2 DONE
