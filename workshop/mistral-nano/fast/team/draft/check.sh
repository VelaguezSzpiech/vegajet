#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export VJ_ALLOW_GPU=0 TMPDIR="$PWD/tmp"
mkdir -p tmp
ulimit -c 0
P=${P:-/srv/dev/projects/m5n-fast}
B=${B:-/srv/dev-bulk/builds/m5n/fast}
flags=(-std=c++20 -g -O0 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -D_GLIBCXX_ASSERTIONS -no-pie -I. -I"$P" -I"$P/tools/m5n")
fast=(-DM5N_FAST_BENCH -DM5N_LONG_SWARM -DM5N_FAST_ARENA -DM5N_TEN -DM5N_WIDE30 -DM5N_PACKED)
check() {
    local name=$1 src=$2; shift 2
    g++ "${flags[@]}" "$@" "$src" -o "tmp/$name"
    "tmp/$name" >"tmp/$name.log" 2>&1 || { tail -30 "tmp/$name.log"; exit 1; }
    tail -1 "tmp/$name.log"
}
python3 -B tests/m5n_fast_k_calibrate.py "$B" >tmp/calibration.log
check check tests/test_m5n_fast_policy.cpp "${fast[@]}"
check fast-wide "$P/tests/test_m5n_wide_sched.cpp" "${fast[@]}"
check plain-wide "$P/tests/test_m5n_wide_sched.cpp"
check lanes "$P/tests/test_m5n_lanes.cpp"
g++ "${flags[@]}" "${fast[@]}" tests/m5n_fast_k_replay.cpp -o tmp/replay
tmp/replay "$B" >tmp/projection.log 2>tmp/projection.err
wc -l tmp/projection.log
