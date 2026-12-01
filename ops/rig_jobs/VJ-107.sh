#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Owner-only; GPU build first: cmake --build build/gpu-gfx906 --target vj107_aql_soak -j2
# Pass: exactly 10000 dispatches, every output word verified, no signal/space
# timeout. rig_queue records ECC; require 0 UE/DE delta. No power/clock writes.
# Full telemetry/perf/parity still use MANUAL_RUN J1/J2, not this microtest.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
tools/rig_queue.sh --cards 0 --label VJ-107-aql -- env VJ_GPU_DEVICES=0 build/gpu-gfx906/vj107_aql_soak build/gpu-gfx906/hsaco/vj_kfd_base.hsaco
