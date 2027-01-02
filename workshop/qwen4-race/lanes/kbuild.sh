#!/bin/bash
# kbuild.sh LANE MODULE [PATTERN]: builds ops/kernels/q4/MODULE.hip of a lane, gates it. Result: MODULE.hsaco and MODULE.co in the lane's build folder.
set -o pipefail; R=/srv/dev/opt/therock-7.12; cd /srv/dev/projects/qwen4-race/lanes/$1/src || exit 1; O=/srv/dev-bulk/builds/qwen4-swarm/lanes/$1; m=$2
nice -n 19 $R/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -I. -Wno-unused-value -x hip ops/kernels/q4/$m.hip -o $O/$m.hsaco || exit 1
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/$m.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/$m.co || exit 1
VEGAJET_ROCM_PATH=$R python3 tools/vj_strict_gate.py $O/$m.co > $O/$m.gate; rc=$?; grep -E "${3:-FAIL|PASS}|FAIL" $O/$m.gate | tail -40; exit $rc
