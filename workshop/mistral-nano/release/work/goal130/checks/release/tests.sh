#!/bin/bash
set -euo pipefail
export TMPDIR="$PWD"
for script in "$S"/tests/test_m5n_{nano,teacher_gate,swarm_score}.py; do
 python3 -IB "$script"
done
node --test "$S"/tests/test_m5n_pi.mjs
g++ -std=c++20 -O2 -I"$S" "$S"/tests/test_m5n_row_codec.cpp -o codec
./codec
g++ -std=c++20 -O2 -I"$S" -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 "$S"/tests/test_m5n_wide_sched.cpp -o sched
./sched
