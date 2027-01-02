#!/bin/bash
set -e
cd /srv/dev-bulk/vj-ds41-swarm/w80_helium_dspark_down_and_markov_crush
hipcc --genco --offload-arch=gfx906 -O3 -mllvm -disable-machine-licm -I/srv/dev-bulk/vj-ds41-swarm/repo/ops/kernels -I/srv/dev-bulk/vj-ds41-swarm/repo/include /srv/dev-bulk/vj-ds41-swarm/repo/ops/kernels/vj_dspark_ultra_v3.hip -o vj_dspark_ultra_v3.hsaco
echo "Compilation successful!"
