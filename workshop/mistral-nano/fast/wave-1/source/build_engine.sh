#!/bin/sh
# Build the Mistral 5 Nano engine and its kernels for gfx906 (CPU only, no GPU access).
#   M5N_PACKED=1 M5N_FUSED_ROWS=1 M5N_MATCH_N32BANK=1 M5N_STACKED_SELECT=1 \
#     M5N_PACKED_SCORE=1 M5N_FULL_CHUNK=1 tools/m5n/build_engine.sh OUTDIR
# Add M5N_INT8_ROWS=1 for Turbo and use a separate output directory.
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
if [ "${M5N_INT8_ROWS:-0}" = 1 ] && [ "$M5N_PACKED" != 1 ]; then
    echo "M5N_INT8_ROWS requires M5N_PACKED=1" >&2
    exit 1
fi
if [ "${M5N_ARCHIVE:-0}" = 1 ] || [ "$M5N_PACKED" = 1 ]; then M5N_LONG_SWARM=1; fi
export M5N_MODULE_PREFIX=
if [ "${M5N_LONG_SWARM:-0}" = 1 ]; then
    long_flag=-DM5N_LONG_SWARM
    export M5N_MODULE_PREFIX=long20_
    export KFLAGS="${KFLAGS:-} $long_flag"
fi
export src out rocm
# The promoted n32bank inherited 14 earlier code objects. Reproduce their
# exact inputs for release comparisons, keeping the packed kernels current.
export n32_sources=
if [ "$M5N_PACKED" = 1 ] && [ "${M5N_MATCH_N32BANK:-0}" = 1 ]; then
    revision=f2bb092f0e195276e95dd8d73ca9286b3e029054
    n32_sources="$out/n32bank-src"
    mkdir -p "$n32_sources/ops/kernels/m5n"
    for file in vj_m5n_attn_body.hiph vj_m5n_gemm_q8.hip vj_m5n_moe_prefill.hip; do
        path=ops/kernels/m5n/$file
        git -C "$src" show "$revision:$path" > "$n32_sources/$path"
    done
fi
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
    file="$src/$k.hip"
    set -- -I"$src"
    if [ -n "$n32_sources" ]; then
        case "${k##*/vj_m5n_}" in
            gemm_q8|gemm_q8_wide|lanes|lanes2|moe_prefill|multi|multi2|overlap_m|split8|stage1|stage1_m|stage1_quick|stage2|wide)
                set -- -I"$n32_sources" "$@"
                if [ -f "$n32_sources/$k.hip" ]; then file="$n32_sources/$k.hip"; fi;;
        esac
    fi
    "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 "$@" ${KFLAGS:-} \
        -I"$src/ops/kernels/m5n" -x hip "$file" -o "$out/$n.hsaco"
    "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out/$n.hsaco" \
        --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out/$n.co"' sh {}
if [ "${M5N_ARCHIVE:-0}" = 1 ] || [ "$M5N_PACKED" = 1 ]; then
    rows=20
    if [ "$M5N_PACKED" = 1 ]; then rows=30; fi
    long_flag="$long_flag -DM5N_TEN -DM5N_WIDE$rows -DM5N_RADIX"
    if [ "$M5N_PACKED" = 1 ]; then
        long_flag="$long_flag -DM5N_PACKED -DM5N_LOAD_SSE2 -DM5N_FAST_ARENA"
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
if [ "$M5N_PACKED" = 1 ]; then
    # Match the expert nibble permutation across decode, draft, cached tails and prefill.
    row_down=
    if [ "${M5N_INT8_ROWS:-0}" = 1 ]; then
        row_down="row_mix_i8 i8down4 i8down8 latent_i8"
        long_flag="$long_flag -DM5N_FUSED_ROWS -DM5N_INT8_ROWS"
    elif [ "${M5N_FUSED_ROWS:-0}" = 1 ]; then
        row_down="rowdown4 rowdown8"
        long_flag="$long_flag -DM5N_FUSED_ROWS"
    fi
    stacked_select=
    if [ "${M5N_STACKED_SELECT:-0}" = 1 ]; then
        stacked_select="stacked_select long_select parallel_select"
        long_flag="$long_flag -DM5N_STACKED_SELECT"
    fi
    packed_score=
    if [ "${M5N_PACKED_SCORE:-0}" = 1 ]; then
        packed_score="packed_score_coarse packed_score_fine"
        long_flag="$long_flag -DM5N_PACKED_SCORE -DM5N_SCORE_COARSE=2 -DM5N_SCORE_FINE=1"
    fi
    full_chunk=
    if [ "${M5N_FULL_CHUNK:-0}" = 1 ]; then
        full_chunk=full_chunk
        long_flag="$long_flag -DM5N_FULL_CHUNK"
    fi
    for name in row_mix up4 up8 down4 down8 $row_down $stacked_select $packed_score $full_chunk gridf8 gridf6 grid8 grid6 xone xpup xpdn; do
        flags=-DM5N_EX8
        case "$name" in
            row_mix) k=row_mix; flags="-DVJ_GEMV_ROWS=2 -DM5N_PACKED";;
            full_chunk) k=full_chunk; flags="-DM5N_TEN -DM5N_WIDE30 -DM5N_RADIX -DM5N_PACKED -DM5N_WAVE_SPLIT -DM5N_LOAD_SSE2";;
            packed_score_fine) k=packed_score; flags="$flags -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 -DSCORE_SPLIT=1 -DSCORE_KEYS=128";;
            packed_score_coarse) k=packed_score; flags="$flags -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 -DSCORE_SPLIT=2 -DSCORE_KEYS=64";;
            parallel_select) k=parallel_select; flags="-DM5N_SLABS=32 -DM5N_HISTS=4";;
            long_select) k=long_select; flags="-DIDX_SHARDS=16 -DIDX_UNROLL=16";;
            stacked_select) k=stacked_select; flags="$flags -DM5N_PACKED -DIDX_SHARDS=16";;
            row_mix_i8) k=row_mix; flags="-DVJ_GEMV_ROWS=2 -DM5N_PACKED -DM5N_INT8_ROWS";;
            i8down*) k=compact; flags="$flags -DM5N_GROUP=${name#i8down} -DM5N_FUSED_ROWS -DM5N_INT8_ROWS";;
            latent_i8) k=latent_i8; flags="$flags -DVJ_GEMV_ROWS=2 -DM5N_PACKED";;
            up*) k=compact; flags="$flags -DM5N_GROUP=${name#up} -DM5N_ROUTE_UP";;
            rowdown*) k=compact; flags="$flags -DM5N_GROUP=${name#rowdown} -DM5N_FUSED_ROWS";;
            down*) k=compact; flags="$flags -DM5N_GROUP=${name#down}";;
            gridf*) k=grid; flags="-DM5N_GRID_M=${name#gridf} -DM5N_GRID_FIXED";;
            grid*) k=grid; flags="-DM5N_GRID_M=${name#grid}";;
            xone) k=moe;;
            xpup) k=moe_prefill; flags="$flags -DM5N_EX8_UP";;
            xpdn) k=moe_prefill;;
        esac
        n=long20_vj_m5n_$name
        d="$src/ops/kernels/m5n"
        "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" \
            $flags -DM5N_LONG_SWARM -I"$d" -x hip "$d/vj_m5n_$k.hip" -o "$out/$n.hsaco"
        "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out/$n.hsaco" \
            --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out/$n.co"
        python3 -B "$src/tools/vj_strict_gate.py" --max-vgpr 48 --src "$d/vj_m5n_$k.hip" \
            --kernarg-map "$src/tools/m5n/compact_abi.txt" "$out/$n.co"
    done
    for name in rf4 rf8 route12 lowdown4 open2 open3 open4 open5 open6 open7 open8 head8 ring inln short pr32 prwide b2 b3 b6 b7 b9 b10 b11 b30 b34 b38 b42 a5 a11 a17 a21 a23 a29 a34 once2 once3 once4 once5 once6 once7 once8 once9 once10 once11 once12 roll7 roll8 roll9 slim2 slim3 slim4 slim5 slim6; do
        flags="-DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30"
        max_vgpr=48
        case "$name" in
            lowdown4) k=low_down; flags="-DM5N_EX8 -DM5N_GROUP=4 -DM5N_LONG_SWARM -DM5N_LOW_DOWN"; max_vgpr=40;;
            open*) k=open_strip; flags="-DM5N_LONG_SWARM -DM5N_EX8 -DM5N_GROUP=4 -DONCE_M=${name#open}"; max_vgpr=40;;
            route12) k=route; flags="$flags -DM5N_GROUP=4 -DM5N_DIRECT_ONLY -DM5N_DIRECT_GROUPED12=1 -DM5N_ROUTE_WAVES=12"; max_vgpr=40;;
            slim*) k=slim_down; flags="$flags -DSLIM_M=${name#slim}"; max_vgpr=40;;
            roll*) k=roll_strip; flags="$flags -DONCE_M=${name#roll}"; max_vgpr=40;;
            once*) k=once_strip; flags="$flags -DONCE_M=${name#once}"; max_vgpr=40;;
            rf*) k=route; flags="$flags -DM5N_GROUP=${name#rf}";;
            head8) k=front;;
            ring) k=running;;
            inln) k=norm3072; flags="$flags -DUNROLL=4 -DOUTPUT=4";;
            short) k=short; flags="$flags -DVJ_Q8_BLOCKED_N=16";;
            pr*) k=gemm_q8; flags="$flags -DM5N_N32_ONLY"; if [ "$name" = prwide ]; then flags="$flags -DM5N_GEMM_WIDE"; fi;;
            a*|b*)
                k=strip
                v=${name#?}
                if [ "$name" = "a$v" ]; then
                    flags="$flags -DM5N_INLINE_SCALES -DGENERIC=0 -DROWS=$((4+v/12)) -DSPLIT_K=$((v%12 < 6 ? 4 : 8)) -DLOCK=$((v%3))"
                else
                    flags="$flags -DGENERIC=$((v>=24)) -DROWS=$((2+v%24/4)) -DSPLIT_K=$((1<<(v%4)))"
                fi;;
        esac
        n=long20_$name
        d="$src/ops/kernels/m5n"
        "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" \
            $flags -I"$d" -x hip "$d/vj_m5n_$k.hip" -o "$out/$n.hsaco"
        "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out/$n.hsaco" \
            --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out/$n.co"
        python3 -B "$src/tools/vj_strict_gate.py" --max-vgpr "$max_vgpr" --src "$d/vj_m5n_$k.hip" \
            --kernarg-map "$src/tools/m5n/compact_abi.txt" "$out/$n.co"
    done
    long_flag="$long_flag -mssse3"
fi
"$rocm/lib/llvm/bin/clang++" $long_flag -O2 -std=c++20 -Wall -I"$src" -I"$src/ops/kernels/m5n" -I"$rocm/include" \
    "$src/tools/m5n/vj_m5n_engine.cpp" "$src/core/gguf_reader.cpp" -o "$out/vj_m5n_engine" \
    -L"$rocm/lib" -lcrypto -lhsa-runtime64 -pthread -Wl,-rpath,"$rocm/lib"
python3 -B "$src/tests/m5n_fast_emu/poll_check.py" "$out"/*.co
echo "built $out"
