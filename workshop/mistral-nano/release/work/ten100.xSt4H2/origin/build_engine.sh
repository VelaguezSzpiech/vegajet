#!/bin/sh
# Build the Mistral 5 Nano engine and its kernels for gfx906 (CPU only, no GPU access).
#   tools/m5n/build_engine.sh OUTDIR
# Then, on a card:
#   gpuq run --cards 1 --wait 600 --max-sec 120 --purpose m5n-engine -- \
#     OUTDIR/vj_m5n_engine --gguf M.gguf --ids 1,2,3 -n 8 --layers 6 --dump OUT
set -eu
src=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:?usage: build_engine.sh OUTDIR}
rocm=${VEGAJET_ROCM_PATH:-/srv/dev/opt/therock-7.12}
mkdir -p "$out"
# Compile both sides of the packed position ABI in the same invocation.
long_flag=
export M5N_PACKED=${M5N_PACKED:-0}
if [ "${M5N_ARCHIVE:-0}" = 1 ] || [ "$M5N_PACKED" = 1 ]; then M5N_LONG_SWARM=1; fi
export M5N_MODULE_PREFIX=
if [ "${M5N_LONG_SWARM:-0}" = 1 ]; then
    long_flag=-DM5N_LONG_SWARM
    export M5N_MODULE_PREFIX=long20_
    export KFLAGS="${KFLAGS:-} $long_flag"
fi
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
    ops/kernels/m5n/vj_m5n_gdp_replay ops/kernels/m5n/vj_m5n_lanes2 ops/kernels/m5n/vj_m5n_overlap_m2 ops/kernels/m5n/vj_m5n_multi2 | xargs -P "${JOBS:-4}" -I{} sh -ec '
    k=$1; n=${M5N_MODULE_PREFIX}$(basename "$k")
    if [ "$M5N_PACKED" = 1 ]; then
        case "$k" in
            */vj_m5n_attn|*/vj_m5n_attn_prefill|*/vj_m5n_prefill_attn_moe) KFLAGS="$KFLAGS -DM5N_PACKED";;
        esac
    fi
    "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" ${KFLAGS:-} \
        -I"$src/ops/kernels/m5n" -x hip "$src/$k.hip" -o "$out/$n.hsaco"
    "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out/$n.hsaco" \
        --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out/$n.co"' sh {}
if [ "${M5N_ARCHIVE:-0}" = 1 ] || [ "$M5N_PACKED" = 1 ]; then
    rows=20
    if [ "$M5N_PACKED" = 1 ]; then rows=30; fi
    long_flag="$long_flag -DM5N_TEN -DM5N_WIDE$rows -DM5N_RADIX"
    if [ "$M5N_PACKED" = 1 ]; then
        long_flag="$long_flag -DM5N_PACKED -DM5N_LOAD_SSE2"
        long_flag="$long_flag -DM5N_WAVE_SPLIT"
        for m in $(seq 8 30); do
            case "$m" in 8|10|16) ilp=2;; *) ilp=1;; esac
            l1=0
            if [ "$m" -ge 18 ]; then l1=1; fi
            n=long20_vj_m5n_reg$m
            "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" $long_flag \
                -DWIDTH="$m" -DILP="$ilp" -DL1="$l1" -x hip "$src/ops/kernels/m5n/vj_m5n_reg.hip" -o "$out/$n.hsaco"
            "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out/$n.hsaco" \
                --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out/$n.co"
        done
        for variant in up10 up_wide out20 out30 five; do
            case "$variant" in
                up10) flags="-DCOALESCED=1 -DSPLIT=4 -DAUX=3";;
                up_wide) flags="-DCOALESCED=1 -DSPLIT=2 -DAUX=3";;
                out20) flags="-DCOALESCED=0 -DSPLIT=2 -DAUX=0";;
                out30) flags="-DCOALESCED=1 -DSPLIT=2 -DAUX=0";;
                five) flags="-DPURE_M";;
            esac
            n=long20_vj_m5n_wave_$variant
            "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" $long_flag $flags \
                -x hip "$src/ops/kernels/m5n/vj_m5n_wave_split.hip" -o "$out/$n.hsaco"
            "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out/$n.hsaco" \
                --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out/$n.co"
        done
    else
        long_flag="$long_flag -DM5N_COW"
    fi
    for part in 1 2 3 4 5 6 7; do
        n=long20_vj_m5n_r${rows}_$part
        "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" $long_flag -DM5N_WIDE_PART=$part \
            -I"$src/ops/kernels/m5n" -x hip "$src/ops/kernels/m5n/vj_m5n_lanes_large.hip" -o "$out/$n.hsaco"
        "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out/$n.hsaco" \
            --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out/$n.co"
    done
fi
"$rocm/lib/llvm/bin/clang++" $long_flag -O2 -std=c++20 -Wall -I"$src" -I"$src/ops/kernels/m5n" -I"$rocm/include" \
    "$src/tools/m5n/vj_m5n_engine.cpp" "$src/core/gguf_reader.cpp" -o "$out/vj_m5n_engine" \
    -L"$rocm/lib" -lcrypto -lhsa-runtime64 -pthread -Wl,-rpath,"$rocm/lib"
python3 -B "$src/tests/m5n_fast_emu/poll_check.py" "$out"/*.co
echo "built $out"
