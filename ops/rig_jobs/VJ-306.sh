#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-306 CPU policy/ledger qualification. NO device access or GPU reservation.
# Pass: Zipf hit-rate gain >= 10 percentage points vs static; uniform zero churn;
# resident+pending and per-step byte caps; last in-flight lease blocks refill;
# copied payload equality vs no promoter in Qwen3MoE/Mixtral CPU references.
# GPU qualification is intentionally SKIP: no DMA/repack/dispatch adapter exists
# in this CPU lane, and the production Ornith oracle is frozen. Do not submit
# speculative bench flags as if they were an executable GPU qualification job.
# Next GPU adapter must queue one command per job with tools/rig_queue.sh,
# --cards 0 --label VJ-306; compare on/off on the SAME build and skew fixture:
# >=1.10x skew, >=0.99x uniform, 129/129 parity, zero RAS errors, p95 stall <=45us.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
build=${1:-build/vj306-cpu}
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
cmake --build "$build" --target test_autocut_promoter vj_promoter_trace vj_ir_autocut_test -j2
ctest --test-dir "$build" -R '^(test_autocut_promoter|test_promoter_cli|vj_ir_autocut_(qwen3moe|mixtral|gptoss))$' --output-on-failure
echo 'SKIP VJ-306 GPU: sealed DMA/repack/decode adapter and real-model A/B not implemented'
