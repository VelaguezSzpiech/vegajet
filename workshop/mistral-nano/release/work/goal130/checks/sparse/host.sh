#!/bin/bash
set -euo pipefail
out=$(dirname "$(realpath "$0")")
export TMPDIR="$out"
W=$(realpath "$out/../..")
B=$(realpath "$W/../ten100.xSt4H2")
src=$(realpath "$W/../../src")
rocm=/srv/dev/opt/therock-7.12
common=(-DM5N_LONG_SWARM -DM5N_TEN -DM5N_WIDE30 -DM5N_RADIX -DM5N_PACKED -DM5N_LOAD_SSE2 -DM5N_WAVE_SPLIT -DM5N_FUSED_ROWS)
sparse=(-DM5N_STACKED_SELECT -DM5N_PACKED_SCORE -DM5N_SCORE_COARSE=2 -DM5N_SCORE_FINE=1 -DM5N_FULL_CHUNK -mssse3)
opts=(-O2 -std=c++20 -Wall -I"$src" -I"$src/ops/kernels/m5n" -I"$rocm/include")
libs=(-L"$rocm/lib" -lcrypto -lhsa-runtime64 -pthread -Wl,-rpath,"$rocm/lib")
for name in n32sparse n32sparse-i8;do
 extra=()
 if [ "$name" = n32sparse-i8 ];then extra=(-DM5N_INT8_ROWS);fi
 "$rocm/lib/llvm/bin/clang++" "${common[@]}" "${extra[@]}" "${sparse[@]}" "${opts[@]}" "$src/tools/m5n/vj_m5n_engine.cpp" "$src/core/gguf_reader.cpp" -o "$out/$name" "${libs[@]}" >"$out/$name.log" 2>&1
 sha256sum "$out/$name"
 if test -f "$W/../$name/SHA256SUMS";then cmp "$out/$name" "$W/../$name/vj_m5n_engine"; fi
done
cd "$B"
sed 's#"\$W/focus" \\#"$TMPDIR/focus" \\#' "$W/bfocus" >"$out/focus-build"
grep -q -F -- '-o "$TMPDIR/focus"' "$out/focus-build"
if grep -q -F -- '-o "$W/focus"' "$out/focus-build"; then exit 1;fi
export W
bash "$out/focus-build" >"$out/focus.log" 2>&1
sha256sum "$out/focus"
cmp "$out/focus" "$W/focus"

