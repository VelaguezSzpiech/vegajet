#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run from a dedicated build directory. No model or device access.
set -euo pipefail
src=$(realpath "$(dirname "$0")")
native=$(realpath "${1:?supply native source directory}")
export TMPDIR=$PWD
inc=(-isystem "$native" -isystem "$native/include")
flags=(-std=c++20 -ffp-contract=off -Wall -Wextra -Werror)
headers=(common trial_config replay draft_rows suffix confidence shadow_kv split_attention partition_index fallback)
controls=(ahead_plan draft_engine copy_draft row_steps)
for h in "${headers[@]}"; do
    printf '#include "%s.hpp"\n' "$h" | g++ "${flags[@]}" -I"$src" -fsyntax-only -x c++ -
done
g++ "${flags[@]}" "${inc[@]}" -O2 "$src/test_decode.cpp" -o decode
/usr/bin/time -v -o cpu.time ./decode >release.log 2>release.err
clang++ "${flags[@]}" "${inc[@]}" -O1 -g -D_GLIBCXX_ASSERTIONS -fno-omit-frame-pointer \
    -fsanitize=address,undefined -fno-sanitize-recover=all "$src/test_decode.cpp" -o decode_san
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./decode_san >san.log 2>san.err
diff -u release.log san.log
for x in "${controls[@]}"; do
    g++ -std=c++20 -O2 "${inc[@]}" "$native/tests/test_hy41_$x.cpp" -o "native_$x"
    "./native_$x" >"native_$x.log"
done
./native_draft_engine q8 >native_q8.log
{
    for h in "${headers[@]}"; do sha256sum "$src/$h.hpp"; done
    sha256sum "$src/test_decode.cpp" "$src/check_decode.sh" decode decode_san
    for x in "${controls[@]}"; do sha256sum "$native/tests/test_hy41_$x.cpp" "native_$x"; done
    sha256sum "$native"/core/hy41_{layout,row_steps,copy_draft,draft,draft_engine,draft_program,draft_skip}.hpp \
        "$native"/ops/kernels/vj_hy41_{best.hiph,index.hip,draft_attn.hip} "$native/tools/hy41_engine_rows.inc"
} >decode.sha256
grep 'CPU PASS' release.log
printf 'PASS: standalone headers, release, sanitizer, native controls\n'
