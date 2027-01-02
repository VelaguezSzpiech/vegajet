#!/bin/bash
# stale_probe.sh SRC OUT MODULES...   every module with both recipes of this lane, from the sources in SRC
S=$1 O=$2; shift 2; cd $S; mkdir -p $O; R=/opt/rocm-6.4.1; T=/srv/dev/opt/therock-7.12
one() { local c=$1 u=$2 tag=$3 k=$4; shift 4; $c/bin/hipcc --genco --offload-arch=gfx906 -fuse-cuid=none -O3 "$@" -o $O/$k.$tag.bundle ops/kernels/$k.hip 2>$O/$k.$tag.err && $u/clang-offload-bundler --type=o --unbundle --input=$O/$k.$tag.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/$k.$tag.hsaco; rm -f $O/$k.$tag.bundle; }
for k in "$@"; do
  one $R $R/llvm/bin fast $k -ffp-contract=fast -Wno-pass-failed -I$S -I$S/ops/kernels -mllvm -disable-machine-licm
  one $R $R/llvm/bin off $k -ffp-contract=off -std=c++17 -I. -x hip
  [ $k != vj_hy41_step ] && [ $k != vj_kfd_base ] || one $T $(dirname $(ls $T/{lib/llvm,llvm}/bin/clang-offload-bundler 2>/dev/null | head -1)) rock $k -ffp-contract=off -std=c++17 -I. -x hip
done
