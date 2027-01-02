#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
W=$(realpath ../..)
S=$(realpath "$W/../../src")
d="$S/ops/kernels/m5n"
r=/srv/dev/opt/therock-7.12
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
compile() {
    local name=$1 file=$2 original=$3
    shift 3
    "$r/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$S" "$@" -DM5N_LONG_SWARM -I"$d" -x hip "$d/vj_m5n_$file.hip" -o "$name.hsaco"
    "$r/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$name.hsaco" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$name.co"
    python3 -IB "$S/tools/vj_strict_gate.py" --max-vgpr 48 --src "$d/vj_m5n_$file.hip" --kernarg-map "$S/tools/m5n/compact_abi.txt" "$name.co"
    cmp "$name.co" "$W/$original"
    cmp "$name.co" "$W/fullset/long20_vj_m5n_$name.co"
    sha256sum "$name.co"
}
compile packed_score_coarse packed_score index2/s2k64.co -DM5N_EX8 -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 -DSCORE_SPLIT=2 -DSCORE_KEYS=64
compile packed_score_fine packed_score index2/s1k128.co -DM5N_EX8 -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 -DSCORE_SPLIT=1 -DSCORE_KEYS=128
compile full_chunk full_chunk att/l2f2h3.co -DM5N_TEN -DM5N_WIDE30 -DM5N_RADIX -DM5N_PACKED -DM5N_WAVE_SPLIT -DM5N_LOAD_SSE2
compile stacked_select stacked_select index/shared16.co -DM5N_EX8 -DM5N_PACKED -DIDX_SHARDS=16

