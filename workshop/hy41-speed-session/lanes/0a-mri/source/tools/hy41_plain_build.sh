#!/bin/bash
# hy41_plain_build.sh   Kernels of lane plain into /srv/dev-bulk/builds/hy41/plain/mod. Call through ../../light.sh.
set -e; cd "$(dirname "$0")/.."; O=${OUT:-/srv/dev-bulk/builds/hy41/plain}; T=/srv/dev/opt/therock-7.12; mkdir -p $O/mod; export TMPDIR=$O ROCM_PATH=$T
one() { n=$1 f=$2; shift 2; $T/bin/hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -fuse-cuid=none -std=c++20 -I. "$@" -x hip ops/kernels/$f -o $O/$n.bundle
    $T/llvm/bin/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/mod/$n.hsaco; rm $O/$n.bundle
    /opt/rocm-6.4.1/llvm/bin/llvm-readelf --notes $O/mod/$n.hsaco | grep -E "\.name: +vj|vgpr_count|sgpr_count|spill|group_segment_fixed|private_segment_fixed|kernarg_segment_size" | tr -s ' ' | tr '\n' ' '; echo; }
S="-DVJ_HY_SITE4 -DVJ_HY_SITE_SEND -DVJ_HY_SITE_LINES"
one ahead_q vj_hy41_ahead.hip -DVG=64 -DAHEAD_V=1 -DLDS=8124            # beside the site
one ahead_p vj_hy41_ahead.hip -DVG=128 -DAHEAD_V=4 -DLDS=320
one ahead_p12 vj_hy41_ahead.hip -DVG=128 -DAHEAD_V=4 -DLDS=320 -DAHEAD_ROWS_P=12u
one site_ahead vj_hy41_site.hip $S -DVJ_HY_SITE_AHEAD
