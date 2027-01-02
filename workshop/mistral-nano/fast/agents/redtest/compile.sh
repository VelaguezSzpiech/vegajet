#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Sequential single-process compile script for cpu_oracle, stock/candidate .co modules, and gfx906 HIP probe.
set -euo pipefail

export VJ_ALLOW_GPU=0
P=${P:-/srv/dev/projects/m5n-fast}
B=${B:-/srv/dev-bulk/builds/m5n/fast}
ROCM=${VJ_THEROCK:-/srv/dev/opt/therock-7.12}
HERE=$(cd "$(dirname "$0")" && pwd)
export TMPDIR="$HERE/tmp"
mkdir -p "$TMPDIR"

MODE=${1:-all}
KFLAGS=(-DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30)

build_cpu() {
    bash "$B/verified-build" redtest-cpu \
        "$ROCM/lib/llvm/bin/clang++" -O2 -std=c++20 -mfma -ffp-contract=on -Wall -Wextra \
        -I"$HERE" -I"$P" -I"$P/ops/kernels/m5n" \
        "$HERE/cpu_oracle.cpp" -o "$HERE/cpu_oracle"
}

build_co_one() {
    local name=$1 src=$2 s=$3
    bash "$B/verified-build" "redtest-$name" \
        bash "$B/compile-co" "$HERE/$name" "$src" "${KFLAGS[@]}" \
        -I"$P" -I"$P/ops/kernels/m5n" "-DSPLIT_K=$s"
}

build_co() {
    local s_filter=${1:-all}
    if [[ "$s_filter" == "4" || "$s_filter" == "all" ]]; then
        build_co_one stock_s4 "$HERE/stock.hip" 4
        build_co_one cand_s4 "$HERE/candidate.hip" 4
    fi
    if [[ "$s_filter" == "8" || "$s_filter" == "all" ]]; then
        build_co_one stock_s8 "$HERE/stock.hip" 8
        build_co_one cand_s8 "$HERE/candidate.hip" 8
    fi
}

build_probe_cold() {
    bash "$B/verified-build" redtest-probe-cold \
        "$ROCM/bin/hipcc" --offload-arch=gfx906 -fuse-cuid=none -O3 -std=c++17 -Wall -Wextra \
        -I"$HERE" -I"$P" -I"$P/ops/kernels/m5n" \
        "$HERE/probe.hip" -o "$HERE/probe"
}

build_probe_only() {
    bash "$B/verified-build" redtest-probe-only \
        "$ROCM/bin/hipcc" --offload-arch=gfx906 -fuse-cuid=none -O3 -std=c++17 -Wall -Wextra \
        -DPROBE_ONLY -I"$HERE" -I"$P" -I"$P/ops/kernels/m5n" \
        "$HERE/probe.hip" -o "$HERE/probe_only"
}

case "$MODE" in
    cpu)
        build_cpu
        ;;
    co)
        build_co "${2:-all}"
        ;;
    probe)
        build_co "${2:-all}"
        build_probe_cold
        ;;
    probe_only)
        build_co "${2:-all}"
        build_probe_only
        ;;
    all)
        build_cpu
        build_co all
        build_probe_cold
        build_probe_only
        ;;
    *)
        echo "usage: $0 [all|cpu|co [4|8|all]|probe [4|8|all]|probe_only [4|8|all]]" >&2
        exit 2
        ;;
esac
