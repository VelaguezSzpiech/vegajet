#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp
T=/srv/dev/opt/therock-7.12
exec 9<../locks/compile_1.lock
flock 9
k=vj_ds41_verify_compact
p=hsaco/$k.hsaco
nice -n15 $T/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -Isnapshot -Isnapshot/ops/kernels -o tmp/$k.bundle snapshot/ops/kernels/$k.hip
$T/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp/$k.bundle --output=$p --unbundle
$T/llvm/bin/llvm-objdump -d --mcpu=gfx906 $p >logs/compact.isa
/opt/rocm/llvm/bin/llvm-readelf -n -S $p >logs/compact.elf
rg '\.text |\.name: +vj_|vgpr_count|spill_count|segment_fixed_size|hidden_block_count_x' logs/compact.elf
if rg 's_bfe_i64|scratch_|flat_(load|store)' logs/compact.isa; then exit 1; fi
python3 -B snapshot/tools/vj_strict_gate.py --max-vgpr 40 --max-lds 16384 --gate-bin-dir cpu --kernarg-map snapshot/ops/kernels/$k.kernargs "$p"
printf '%s %s %s\n' "$(sha256sum "$p"|cut -d' ' -f1)" "$(stat -c%s "$p")" "$k.hsaco" >hsaco/SHA256SUMS
