#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp
T=/srv/dev/opt/therock-7.12
R=$PWD/../repo
out=$1; shift
src=$PWD/src
if [[ $out == baseline ]]; then src=$R; fi
exec 9<../locks/compile_1.lock
flock 9
for k in "$@"; do
 f=(); case $k in
 gu12) s=gu_m12_compact;;
 gu*) s=gu_compact; f=(-DVJ_VERIFY_MAXM=${k#gu});;
 down*) s=down_v5; if [[ $k == down12 ]]; then f=(-DVJ_VERIFY_M12); fi;; esac
 p=$out/vj_ds41_verify_pmc_$k
 nice -n15 $T/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I "$src" -I "$R" -I "$R/ops/kernels" -DVJ_VERIFY_PMC -mllvm -disable-machine-licm "${f[@]}" -o tmp/$k.bundle $src/ops/kernels/vj_ds41_verify_$s.hip
 $T/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp/$k.bundle --output=$p.hsaco --unbundle
 $T/llvm/bin/llvm-objdump -d --mcpu=gfx906 $p.hsaco > $p.isa
 /opt/rocm/llvm/bin/llvm-readelf -n -S $p.hsaco > $p.elf
 grep -E '\.text |\.name: +vj_|vgpr_count|spill_count|segment_fixed_size' $p.elf
done
