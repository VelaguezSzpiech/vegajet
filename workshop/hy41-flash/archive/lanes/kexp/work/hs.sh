#!/bin/bash
# hs.sh OUTDIR NAME SRC [FLAGS...]  compile one hsaco to builds/hy41/kexp/hs/OUTDIR/NAME.hsaco, ISA next to it, short summary
set -eu
R=/srv/dev/projects/hy41-flash/kexp; B=/srv/dev-bulk/builds/hy41/kexp/hs/$1; mkdir -p "$B"; n=$2; s=$3; shift 3
export ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH; cd $R/src
nice hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 "$@" -o "$B/$n.bundle" ops/kernels/$s
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$B/$n.bundle" --output="$B/$n.hsaco" --unbundle
llvm-objdump -d "$B/$n.hsaco" > "$B/$n.isa"
llvm-readelf --notes "$B/$n.hsaco" | grep -E '\.name: +vj|vgpr_count|vgpr_spill|sgpr_spill|group_segment_fixed|private_segment_fixed|sgpr_count' | tr -s ' ' | tr '\n' ' '; echo
(cd "$B"; for f in *.hsaco; do echo "$(sha256sum "$f" | cut -d' ' -f1) $(stat -c%s "$f") $f"; done > SHA256SUMS)
