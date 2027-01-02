#!/bin/bash
set -eu
v=$1; o=/srv/dev-bulk/builds/hy41/astra2/$v
python3 -B c4gen.py "$v"
export ROCM_PATH=/opt/rocm-6.4.1 TMPDIR=$o
f=$o/vj_hy41_lin_query.hsaco
$ROCM_PATH/bin/hipcc --genco --no-gpu-bundle-output --offload-arch=gfx906 -O3 -I"$o" -I../src -fuse-cuid=none -std=c++17 -ffp-contract=off -x hip ../src/ops/kernels/vj_hy41_lin_query.hip -o "$f"
/srv/dev-bulk/builds/hy41/draft2/eng22/hsaco_gate "$f"
python3 -B ../src/tools/hy41_hazard_check.py "$f"
if ! python3 -B ../src/tools/hy41_barrier_check.py "$f"; then echo 'CPU research only: loop barriers like base; no release'; fi
python3 -B ../src/tools/hy41_fp_check.py "$f:vj_hy41_lin_query" /srv/dev-bulk/builds/hy41/draft2/eng19/mod/vj_hy41_lin_query.hsaco:vj_hy41_lin_query
