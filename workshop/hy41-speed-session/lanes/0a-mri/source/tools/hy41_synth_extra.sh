#!/bin/bash
# Offline compilation; does not open a device. Invoke through light.sh or heavy.sh.
# Build one named module at a time into OUT/mod. Run hy41_build.sh gates and
# regenerate the SHA256SUMS for the final module directory before a gated run.
set -euo pipefail
cd "$(dirname "$0")/.."
D=${OUT:?Set OUT to a separate build directory}
R=${VEGAJET_ROCM_PATH:?Set VEGAJET_ROCM_PATH to the TheRock installation}
export TMPDIR=$D
mkdir -p "$D/mod"
name=${1:?Specify head_screen6, head_pick6, stack_push2, ordered, ordered_split or ordered_pipe}
src=$name; opts=(); limit=48
case "$name" in
    head_screen6) opts=(-DVJ_SCREEN_ONLY);;
    head_pick6) src=head_screen6; opts=(-DVJ_PICK_ONLY);;
    stack_push2) opts=(-ffp-contract=off -mllvm -disable-machine-licm);;
    ordered) opts=(-ffp-contract=off); limit=64;;
    ordered_split|ordered_pipe) opts=(-ffp-contract=off);;
    *) echo "Unsupported module: $name" >&2; exit 2;;
esac
input=ops/kernels/vj_hy41_$src.hip
obj=$D/mod/vj_hy41_$name.hsaco
bundle=$D/vj_hy41_$name.bundle
"$R/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I. "${opts[@]}" -x hip "$input" -o "$bundle"
"$R/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$bundle" --output="$obj"
python3 -B tools/vj_strict_gate.py --max-vgpr "$limit" --src "$input" "$obj"
sha256sum "$obj"
