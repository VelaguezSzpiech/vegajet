#!/bin/sh
# k.sh OUT kernel... : compile single kernels and gate them
cd /srv/dev-bulk/builds/m5n/batch2/src; out=$1; shift; mkdir -p $out; rocm=/srv/dev/opt/therock-7.12
for n in "$@"; do rm -f $out/$n.co $out/$n.hsaco $out/$n.gate; done
for n in "$@"; do ( nice -n 19 $rocm/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I. -Iops/kernels/m5n -x hip ops/kernels/m5n/$n.hip -o $out/$n.hsaco 2>&1 | grep -E "error|warning|note" | head -30
$rocm/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$out/$n.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$out/$n.co
python3 -B /srv/dev-bulk/builds/m5n/neon220/src/tools/vj_strict_gate.py $out/$n.co --max-vgpr 48 > $out/$n.gate 2>&1; echo "$n gate rc=$?" ) & done; wait
