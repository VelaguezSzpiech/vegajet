#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD/build" LC_ALL=C ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1
for s in source/tests/test_hy41_{wide_spec,synth_guard}.cpp ../4-spec-c2-c3/build/test_spec_rows.cpp ../6a-dfly21-multislot/build/test_dfly_multislot.cpp; do
 out=build/$(basename "$s" .cpp)
 g++ -std=c++20 -O1 -g1 -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie -Isource -Isource/include -I/usr/include/libdrm "$s" -o "$out"
 "$out" >"$out.log"
 tail -2 "$out.log"
done
