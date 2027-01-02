#!/bin/bash
# sim_tiles.sh   the same expert work as tiles of 8 and of 16 in the simulator, 40 pairs. CPU only.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/prefill/engine_v9; E=/srv/dev-bulk/builds/hy41/prefill/engine_v8/mod/vj_hy41_prefill_expert.hsaco
for a in "iq4xs up" "iq4xs down" "iq3s up" "iq3s down" "iq2s up"; do SIM_WORKERS=4 $R/sim.sh timeout 1500 /srv/dev/projects/irongate/sim/forecast $O/tiles_probe $E $O/objs/vj_hy41_prefill_tiles.hsaco $a 40; echo "rc=$? $a"; done
