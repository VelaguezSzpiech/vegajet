#!/bin/bash
set -eu
v=$1; o=/srv/dev-bulk/builds/hy41/astra2/qkg5/$v
python3 -B g5gen.py "$v"
export ROCM_PATH=/opt/rocm-6.4.1 TMPDIR=$o
f=$o/qkg.hsaco
$ROCM_PATH/bin/hipcc --genco --no-gpu-bundle-output --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -ffp-contract=off -mllvm -structurizecfg-skip-uniform-regions -x hip "$o/qkg.hip" -o "$f"
/srv/dev-bulk/builds/hy41/draft2/eng24/hsaco_gate "$f"
python3 -B ../src/tools/hy41_hazard_check.py "$f"
python3 -B ../src/tools/hy41_barrier_check.py "$f"
python3 -B ../src/tools/hy41_fp_check.py "$f:vj_hy41_lin_qk_t" /srv/dev-bulk/builds/hy41/draft2/eng24/mod/vj_hy41_trips2.hsaco:vj_hy41_lin_qk_t
