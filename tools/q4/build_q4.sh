#!/bin/sh
# Build the Neon Qwen4-35B-A3B engine and all gfx906 kernels (CPU only, -P 4, nice 19)
# and run tools/vj_strict_gate.py on every compiled .co code object.
set -eu
src=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:?usage: build_q4.sh OUTDIR [--kernels-only]}
case "$#:${2:-}" in
  1:|2:--kernels-only) ;;
  *) echo 'usage: build_q4.sh OUTDIR [--kernels-only]' >&2; exit 2 ;;
esac
rocm=${VEGAJET_ROCM_PATH:-/srv/dev/opt/therock-7.12}
mkdir -p "$out"
export src out rocm

printf '%s\n' vj_q4_gemv vj_q4_hc_ple vj_q4_lin_attn vj_q4_full_attn vj_q4_moe vj_q4_kquant vj_q4_moe_grp vj_q4_tp3_fused | \
xargs -P "${JOBS:-4}" -I{} sh -ec '
  k=$1
  # -ffp-contract=off: only a written fmaf is one; otherwise the compiler merges sums differently in every kernel and one row and several rows round differently.
  nice -n 19 "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 \
      -I"$src" -x hip "$src/ops/kernels/q4/$k.hip" -o "$out/$k.hsaco"
  "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out/$k.hsaco" \
      --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out/$k.co"
' sh {}

# The modules of the swarm engine need C++20.
printf '%s\n' vj_q4_attn vj_q4_check_half vj_q4_draft vj_q4_gdn_check vj_q4_gdn_half vj_q4_mix vj_q4_moe_l vj_q4_rows vj_q4_scan vj_q4_xchg vj_q4_tg_index vj_q4_tg_conv | \
xargs -P "${JOBS:-4}" -I{} sh -ec '
  k=$1
  nice -n 19 "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Wno-unused-value \
      -I"$src" -x hip "$src/ops/kernels/q4/$k.hip" -o "$out/$k.hsaco"
  "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out/$k.hsaco" \
      --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out/$k.co"
' sh {}

for f in "$out"/*.co; do
  VEGAJET_ROCM_PATH="$rocm" python3 "$src/tools/vj_strict_gate.py" "$f"
done

# Cross-build and gate the real device objects independently of the optional
# engine host. This arm does not weaken/bypass any device or thermal check.
if [ "${2:-}" = "--kernels-only" ]; then
  echo "BUILT AND GATED: native gfx906 modules"
  exit 0
fi

nice -n 19 "$rocm/lib/llvm/bin/clang++" -O2 -std=c++20 -Wall -Wextra -Wno-unused-function \
    -I"$src" -I"$rocm/include" \
    "$src/tools/q4/vj_q4_engine.cpp" "$src/core/gguf_reader.cpp" \
    -o "$out/vj_q4_engine" \
    -L"$rocm/lib" -lhsa-runtime64 -pthread -Wl,-rpath,"$rocm/lib"

echo "BUILT AND GATED: $out/vj_q4_engine"
