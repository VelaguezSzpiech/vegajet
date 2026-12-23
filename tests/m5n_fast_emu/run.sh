#!/bin/sh
# run.sh WORKDIR: the fast verify kernels (M = 2..4 rows in one launch) against the one-token kernels (one launch per row)
# on the CPU. Whole kernels run on the same random input, chained as in the engine; every output row must match byte for byte.
# Checks the source, not the compiled GPU code (register pins and scheduling barriers are empty here). hipcc picks which
# product of a * b + c * d stays unfused; fma_shapes.sh compares that in the .co files of the two paths.
set -eu
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../.." && pwd); w=$1
rm -rf "$w/src"; mkdir -p "$w/src/tools/m5n"
cp -r "$root/ops" "$root/core" "$w/src/"; cp "$root/tools/m5n/emu.hpp" "$w/src/tools/m5n/"
sed -i 's/extern __shared__ \(.*\) uint8_t lds\[\];/static \1 uint8_t lds[65536];/' "$w/src/ops/kernels/vj_gemv_q8_body.hiph" "$w/src/ops/kernels/m5n/vj_m5n_lanes.hip"
sed -i 's/asm volatile("s_waitcnt[^;]*;//' "$w"/src/ops/kernels/m5n/*.hip*
# The head norm of the one-token kernels as hipcc fuses it on gfx906: x * x first (the CPU compiler would start with y * y).
sq='float ss = v\[c\].x \* v\[c\].x + v\[c\].y \* v\[c\].y + v\[c\].z \* v\[c\].z + v\[c\].w \* v\[c\].w;'
grep -q "$sq" "$w/src/ops/kernels/vj_gemv_q8_body.hiph"
sed -i "s/$sq/float ss = fmaf(v[c].w, v[c].w, fmaf(v[c].z, v[c].z, fmaf(v[c].y, v[c].y, v[c].x * v[c].x)));/" "$w/src/ops/kernels/vj_gemv_q8_body.hiph"
cxx=${CXX:-${ROCM_PATH:-/opt/rocm}/lib/llvm/bin/clang++}
inc="-I$here -I$w/src -I$w/src/tools/m5n -I$w/src/ops/kernels -I$w/src/ops/kernels/m5n"
f="-std=c++17 -O2 -mfma -mf16c -ffp-contract=on -Wno-everything -fPIC -shared -fvisibility-inlines-hidden -Wl,-Bsymbolic $inc"
jobs=${JOBS:-6}  # processes at once, compilers and tests alike
{
    for k in set stage1 stage2 overlap ar_mix glue attn gemv gemv_m stage1_m overlap_m draft_head gemv_m8 lanes wide rows8 split8 stage1_quick up_wide1; do
        file=ops/kernels/m5n/vj_m5n_$k.hip; [ $k = gemv ] && file=ops/kernels/vj_gemv_q8_fused.hip
        echo "$cxx $f -DT_$k '-DKERNEL_FILE=\"$file\"' $here/kernel.cpp -o $w/$k.so"
    done
    echo "$cxx -std=c++17 -O2 -mf16c -Wall $inc $here/main.cpp -ldl -o $w/main"
    # the prefill products, 8-byte and 16-byte LDS reads
    g="$cxx -std=c++17 -O2 -mfma -mf16c -ffp-contract=on -Wno-everything $inc $here/gemm_test.cpp"
    echo "$g -o $w/gemm_old"; echo "$g -DWIDE -o $w/gemm_wide"
} > "$w/build.list"
tr '\n' '\0' < "$w/build.list" | xargs -0 -n 1 -P "$jobs" sh -c
# Cases: rows, position, rank; "lanes" (steps over several chats): rank, sparse threshold, then lane:position[:rows]; "split": the
# same with the kernels of --step-opts router-split. CASES: a pattern that picks some of them.
cat > "$w/one.sh" <<'E'
w=$1; set -- $2
[ "$1" = split ] || exec "$w/main" "$w" "$@"
shift; M5N_ROUTER_SPLIT=1 exec "$w/main" "$w" lanes "$@"
E
grep -E "${CASES:-.}" <<'E' > "$w/case.list"
lanes 1 300 7:0 6:12 5:299 4:300 3:301 2:7 1:8 0:640
split 1 300 7:0 6:12 5:299 4:300 3:301 2:7 1:8 0:640
lanes 2 300 0:298:3 1:0:3 5:64:2
split 2 300 0:298:3 1:0:3 5:64:2
lanes 0 300 0:5 1:299 2:300 3:1 4:0 5:127 6:128
split 0 300 0:5 1:299 2:300 3:1 4:0 5:127 6:128
lanes 2 200 6:199:3 0:0 2:77:2
split 2 200 6:199:3 0:0 2:77:2
lanes 1 300 0:1 1:2 2:3 4:500 7:41
split 1 300 0:1 1:2 2:3 4:500 7:41
lanes 0 256 0:255 1:256 2:0 3:129
lanes 1 300 0:299 1:300 3:640
lanes 2 300 5:7:2 1:298:2
lanes 0 300 0:0 2:13
4 21 0
4 1 2
4 0 1
3 7 0
3 2 1
2 13 2
2 0 0
0 0 0
router
E
tr '\n' '\0' < "$w/case.list" | xargs -0 -n 1 -P "$jobs" sh "$w/one.sh" "$w"
"$w/gemm_old" "$w/gemm_old.bin"; "$w/gemm_wide" "$w/gemm_wide.bin"; cmp "$w/gemm_old.bin" "$w/gemm_wide.bin"
