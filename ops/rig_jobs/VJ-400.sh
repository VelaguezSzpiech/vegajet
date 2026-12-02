#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-400 CPU/disk job: deliberately NO rig_queue and NO /dev/kfd access.
# Pass: every source byte read, no I/O error, a finite positive loader GB/s
# recorded with backend/direct/registered/pinned flags; then the CPU-only
# follow-ups (upload host leases in test_vj400_upload, DDR OffloadBackend output
# equality/accounting in test_vj400_ddr) exit 0. This is NOT a GPU or
# serving-speed gate; compare to fio separately before claiming disk efficiency.
# Optional arguments are the already-built binary and destination log.
set -euo pipefail
: "${VEGAJET_MODEL_PATH:?set VEGAJET_MODEL_PATH}"
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
if [[ $# == 0 ]]; then
    cmake -S . -B build/vj400-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
    cmake --build build/vj400-cpu --target vj_loader_bench test_vj400_upload test_vj400_ddr -j2
fi
exe=${1:-build/vj400-cpu/vj_loader_bench}
log=${2:-/data/vegajet/rig-results/VJ-400-loader.txt}
mkdir -p "$(dirname "$log")"
"$exe" --model "$VEGAJET_MODEL_PATH" --load-only | tee "$log"
# CPU-only follow-ups: no device, no queue. The GPU H2D uploader is the separate MANUAL_RUN step VJ-400-upload-h2d
# (vj400_upload_bench through core/upload_device_sdma.hpp); these tests prove the upload-lease protocol and the
# adapter's device-less refusals, not the engine legs.
for t in test_vj400_upload test_vj400_ddr; do
    if [[ ! -x $(dirname "$exe")/$t ]]; then
        echo "SKIP $t: not built next to $exe (build it with -j2)" >&2
        continue
    fi
    "$(dirname "$exe")/$t" "$(dirname "$log")" | tee "$(dirname "$log")/$t.txt"
done
