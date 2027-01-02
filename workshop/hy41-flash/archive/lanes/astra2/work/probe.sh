#!/bin/bash
set -eu
v=$1; o=/srv/dev-bulk/builds/hy41/astra2/$v
python3 -B gen.py "$v"
export ROCM_PATH=/opt/rocm-6.4.1 TMPDIR=$o
f=$o/vj_hy41_trips2.hsaco
$ROCM_PATH/bin/hipcc --genco --no-gpu-bundle-output --offload-arch=gfx906 -O3 -I"$o" -I../src -fuse-cuid=none -std=c++17 -ffp-contract=off -x hip $o/vj_hy41_trips2.hip -o $f
/srv/dev-bulk/builds/hy41/draft2/eng18/hsaco_gate $f
python3 -B ../src/tools/hy41_hazard_check.py $f
python3 -B ../src/tools/hy41_barrier_check.py $f
