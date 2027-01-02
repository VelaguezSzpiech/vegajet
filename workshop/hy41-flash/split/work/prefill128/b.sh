#!/bin/bash
# b.sh NAME -DFLAGS  -> split9/p128/NAME.hsaco
set -eu; W=/srv/dev/projects/hy41-flash/split/work/prefill128; O=/srv/dev-bulk/builds/hy41/split9/p128; n=$1; shift; T=/opt/rocm-6.4.1; export TMPDIR=$O
timeout 100 $T/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I/srv/dev/projects/hy41-flash/prefill/src "$@" -x hip ${SRC:-$W/gemm_rot.hip} -o $O/last.bundle
$T/llvm/bin/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/last.bundle --output=$O/$n.hsaco; $T/llvm/bin/llvm-objdump -d $O/$n.hsaco > $O/$n.isa
$T/llvm/bin/llvm-readelf --notes $O/$n.hsaco | grep -E '\.name: +vj|vgpr_count|vgpr_spill|sgpr_spill|private_segment_fixed' | tr -s ' ' | tr '\n' ' '; echo "$(stat -c %s $O/$n.hsaco) $n"
