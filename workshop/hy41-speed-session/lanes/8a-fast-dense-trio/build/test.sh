#!/bin/bash
set -eu
export TMPDIR="$PWD/build" TMP="$PWD/build" TEMP="$PWD/build" HOME="$PWD/build" UBSAN_OPTIONS=halt_on_error=1
cd source
n=test_hy41_$1
opts=()
# simd::g_rowx is shared between workers; use the default single-host-thread emulator.
g++ -std=c++20 -O2 -ffp-contract=off -DHY41_EMU -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie -pthread -I. "${opts[@]}" tests/$n.cpp -o "$TMPDIR/$n"
"$TMPDIR/$n"
