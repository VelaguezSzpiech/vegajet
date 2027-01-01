#!/bin/bash
set -eu
cd "$(dirname "$0")"
src=$(realpath ../../src)
export TMPDIR="$PWD" OMP_NUM_THREADS=1
for mode in 20 10 8; do
    flags=-DM5N_TEN
    if [ "$mode" = 20 ]; then flags="$flags -DM5N_WIDE20"; fi
    if [ "$mode" = 8 ]; then flags=""; fi
    for test in lane_tiles wide_sched; do
        g++ -DM5N_LONG_SWARM -DM5N_COW $flags -O1 -std=c++20 -Wall -Wextra -Werror -I"$src" "$src/tests/test_m5n_$test.cpp" -o "${test}$mode"
        "./${test}$mode" 2>"${test}$mode.log"
    done
done
