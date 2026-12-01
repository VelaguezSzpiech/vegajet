#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-400 CPU/disk job: deliberately NO rig_queue and NO /dev/kfd access.
# Pass: every source byte read, no I/O error, a finite positive loader GB/s
# recorded with backend/direct/registered/pinned flags. This is NOT a GPU or
# serving-speed gate; compare to fio separately before claiming disk efficiency.
# Optional arguments are the already-built binary and destination log.
set -euo pipefail
: "${VEGAJET_MODEL_PATH:?set VEGAJET_MODEL_PATH}"
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
if [[ $# == 0 ]]; then
    cmake -S . -B build/vj400-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
    cmake --build build/vj400-cpu --target vj_loader_bench -j2
fi
exe=${1:-build/vj400-cpu/vj_loader_bench}
log=${2:-/data/vegajet/rig-results/VJ-400-loader.txt}
mkdir -p "$(dirname "$log")"
"$exe" --model "$VEGAJET_MODEL_PATH" --load-only | tee "$log"
