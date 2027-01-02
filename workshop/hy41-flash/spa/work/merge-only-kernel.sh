#!/bin/bash
# kernel.sh NAME [flags]   one kernel file -> prod/k/vj_hy41_NAME.hsaco with the register check
S=/srv/dev/projects/hy41-flash/spa/src; O=/srv/dev-bulk/builds/hy41/s1227b/spa; K=$O/merge-only; export TMPDIR=$O/tmp ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH; mkdir -p $K; n=$1; shift
rm -f $K/$n.bundle $K/vj_hy41_$n.hsaco; $S/../../heavy.sh hipcc --genco --offload-arch=gfx906 -O3 -std=c++17 -ffp-contract=off -fuse-cuid=none "$@" -I$K/inc -I$S -o $K/$n.bundle $K/inc/ops/kernels/vj_hy41_$n.hip 2>&1 | tee $K/build.log | grep -E 'error' | head
[ -s $K/$n.bundle ] || { echo "FAIL: $n did not compile"; exit 1; }; clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$K/$n.bundle --output=$K/vj_hy41_$n.hsaco --unbundle && llvm-objdump -d $K/vj_hy41_$n.hsaco > $K/vj_hy41_$n.isa && python3 -B $S/../../attn/work/check.py $K/vj_hy41_$n.hsaco $K/vj_hy41_$n.isa | sort -u
