#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../source"
export TMPDIR=$(realpath ../build)
python3 -B tests/hy41_m12_down_ref.py >../build/hy41_m12_down_ref.inc
run() {
    local t=../build/emu_$1_$2_$3
    g++ -std=c++20 -O3 -march=native -ffp-contract=off -fno-strict-aliasing -I. -I../build -DGF=$1 -DUF=$2 -DDF=$3 tests/test_hy41_moe_m12.cpp -o "$t" && "$t"
}
pids=()
for spec in '16 16 18' '18 18 18' '21 21 21' '22 22 23' '22 18 21' '23 23 23'; do
    run $spec >"../build/emu_${spec// /_}.log" 2>&1 & pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
