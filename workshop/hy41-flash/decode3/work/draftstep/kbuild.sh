#!/bin/bash
# kbuild.sh NAME...   draft kernels of w-early into dsite/mod with the flags of lane draft (buildblock.sh); through ../../../light.sh
set -eu; cd /srv/dev-bulk/builds/hy41/decode3/w-early; B=/srv/dev-bulk/builds/hy41/decode3/dsite; export TMPDIR=$B/tmp ROCM_PATH=/srv/ai/toolchains/therock-7.12; export PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH
for k in "$@"; do n=vj_hy41_draft_$k
 timeout 600 hipcc -std=c++20 -O3 -ffp-contract=off -fuse-cuid=none -I. -parallel-jobs=1 --offload-arch=gfx906 -DHY41_DRAFT_SEPARATE_APPEND --genco ops/kernels/$n.hip -o $B/$n.bundle
 clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$B/$n.bundle --output=$B/mod/$n.hsaco
 python3 -B tools/vj_strict_gate.py --skip-manifest --gate-bin-dir /srv/dev-bulk/builds/hy41/draft/gatebin --max-vgpr ${VG:-64} $B/mod/$n.hsaco || true
done
