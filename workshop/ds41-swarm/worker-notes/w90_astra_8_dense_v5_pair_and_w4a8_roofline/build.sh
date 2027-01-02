#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp ROCM_PATH=/srv/dev/opt/therock-7.12 HIP_PLATFORM=amd
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
mkdir -p tmp logs hsaco
exec 8<../locks/compile_0.lock 9<../compile_0.lock
flock 8; flock 9
src=work/ops/kernels/vj_ds41_verify_dense_pair.hip
for m in ${*:-4 6 12}; do
 n=vj_ds41_verify_dense_pair_m$m
 nice -n15 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I "$PWD/work" -DVJ_PAIR_M=$m -mllvm -disable-machine-licm -o tmp/$n.bundle $src
 nice -n15 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp/$n.bundle --output=tmp/$n.elf --unbundle
 llvm-objdump -d --mcpu=gfx906 tmp/$n.elf > logs/$n.isa
 size -A tmp/$n.elf | grep .text
 /opt/rocm/llvm/bin/llvm-readelf -n tmp/$n.elf | grep -E ' (\.name: +vj_|\.vgpr_count:|\.group_segment_fixed_size:|\.private_segment_fixed_size:|\.vgpr_spill_count:|\.sgpr_spill_count:)' | xargs -n12
done
