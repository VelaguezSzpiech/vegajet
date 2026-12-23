#!/bin/sh
# Build the Mistral 5 Nano engine and its kernels for gfx906 (CPU only, no GPU access).
#   tools/m5n/build_engine.sh OUTDIR
# Then, on a card:
#   gpuq run --cards 1 --wait 600 --max-sec 120 --purpose m5n-engine -- \
#     OUTDIR/vj_m5n_engine --gguf M.GGUF --ids 1,2,3 -n 8 --layers 6 --dump OUT
set -eu
src=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:?usage: build_engine.sh OUTDIR}
rocm=${VEGAJET_ROCM_PATH:-${ROCM_PATH:-/opt/rocm}}
mkdir -p "$out"
export src out rocm
# LEGACY=1: also the unmerged GDP kernels for --legacy-kernels (comparison only; they fail the gates).
# JOBS: compiler processes (default 4, the site limit; use 2 while a GPU job runs).
printf '%s\n' ops/kernels/vj_gemv_q8_fused ${LEGACY:+ops/kernels/vj_m5n_gdp} ops/kernels/m5n/vj_m5n_moe \
    ops/kernels/m5n/vj_m5n_attn ops/kernels/m5n/vj_m5n_glue ops/kernels/m5n/vj_m5n_set \
    ops/kernels/m5n/vj_m5n_stage1 ops/kernels/m5n/vj_m5n_stage2 ops/kernels/m5n/vj_m5n_ar_mix ops/kernels/m5n/vj_m5n_overlap \
    ops/kernels/m5n/vj_m5n_set4 ops/kernels/m5n/vj_m5n_attn_down ops/kernels/m5n/vj_m5n_multi ops/kernels/m5n/vj_m5n_mtp \
    ops/kernels/m5n/vj_m5n_gemm_q8 ops/kernels/m5n/vj_m5n_gdp_prefill ops/kernels/m5n/vj_m5n_ar_prefill \
    ops/kernels/m5n/vj_m5n_moe_prefill ops/kernels/m5n/vj_m5n_attn_prefill ops/kernels/m5n/vj_m5n_prefill_attn_moe \
    ops/kernels/m5n/vj_m5n_prefill_glue \
    ops/kernels/m5n/vj_m5n_gemv_m ops/kernels/m5n/vj_m5n_stage1_m ops/kernels/m5n/vj_m5n_overlap_m ops/kernels/m5n/vj_m5n_draft_head \
    ops/kernels/m5n/vj_m5n_gemv_m8 ops/kernels/m5n/vj_m5n_lanes ops/kernels/m5n/vj_m5n_wide ops/kernels/m5n/vj_m5n_rows8 ops/kernels/m5n/vj_m5n_split8 ops/kernels/m5n/vj_m5n_stage1_quick ops/kernels/m5n/vj_m5n_up_wide1 ops/kernels/m5n/vj_m5n_cache ops/kernels/m5n/vj_m5n_gemm_q8_wide \
    ops/kernels/m5n/vj_m5n_lanes2 ops/kernels/m5n/vj_m5n_overlap_m2 ops/kernels/m5n/vj_m5n_multi2 | xargs -P "${JOBS:-4}" -I{} sh -ec '
    k=$1; n=$(basename "$k")
    "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" ${KFLAGS:-} \
        -I"$src/ops/kernels/m5n" -x hip "$src/$k.hip" -o "$out/$n.hsaco"
    "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out/$n.hsaco" \
        --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out/$n.co"' sh {}
"$rocm/lib/llvm/bin/clang++" -O2 -std=c++20 -Wall -I"$src" -I"$src/ops/kernels/m5n" -I"$rocm/include" \
    "$src/tools/m5n/vj_m5n_engine.cpp" "$src/core/gguf_reader.cpp" -o "$out/vj_m5n_engine" \
    -L"$rocm/lib" -lhsa-runtime64 -pthread -Wl,-rpath,"$rocm/lib"
python3 -B "$src/tests/m5n_fast_emu/poll_check.py" "$out"/*.co
echo "built $out"
