#!/bin/bash
# kb.sh MODULE OUTDIR [PATTERN]: builds ops/kernels/q4/MODULE.hip of swarm-attn into OUTDIR and gates it
set -o pipefail; R=/srv/dev/opt/therock-7.12; cd /srv/dev/projects/qwen4-race/lanes/attn/src || exit 1; m=$1; O=$2
nice $R/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -I. -Wno-unused-value -x hip ops/kernels/q4/$m.hip -o $O/$m.hsaco || exit 1
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/$m.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/$m.co || exit 1
VEGAJET_ROCM_PATH=$R python3 tools/vj_strict_gate.py $O/$m.co > $O/$m.gate; rc=$?; grep -E "${3:-PASS}|FAIL" $O/$m.gate; exit $rc
