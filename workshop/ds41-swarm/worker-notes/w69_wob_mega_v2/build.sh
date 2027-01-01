#!/bin/bash
# Reproduce vj_ds41_raw_wob_mega.hsaco with the hard-gate command sequence.
set -eu
cd "$(dirname "$0")"
CC=/srv/dev/opt/therock-7.12/bin/hipcc
BUNDLER=/srv/dev/opt/therock-7.12/lib/llvm/bin/clang-offload-bundler
OBJDUMP=/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump
SRC=src_tree/ops/kernels/vj_ds41_raw_wob_mega.hip
# src_tree/ops/kernels is a symlink farm to repo/ops/kernels; overlay the two
# modified translation units so the literal -I repo-only command resolves them.
cp vj_ds41_hc_boundary_fused.hip src_tree/ops/kernels/
cp vj_ds41_raw_mega_recv.hip src_tree/ops/kernels/
$CC --genco --offload-arch=gfx906 -O3 -fuse-cuid=none \
    -I /srv/dev-bulk/vj-ds41-swarm/repo -o /tmp/w69.bundle "$SRC"
$BUNDLER --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --unbundle \
    --inputs=/tmp/w69.bundle --outputs=vj_ds41_raw_wob_mega.hsaco 2>/dev/null
$OBJDUMP -d --mcpu=gfx906 vj_ds41_raw_wob_mega.hsaco > candidate.s
rm -f /tmp/w69.bundle
python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 \
    --gate-bin-dir /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu \
    --kernarg-map abi.map vj_ds41_raw_wob_mega.hsaco
