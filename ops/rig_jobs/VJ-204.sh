#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-204 rig job list (critical path: Ornith on the universal IR, bit-exact vs the frozen oracle).
# Run the jobs IN ORDER on the rig host from a checkout of sprint/v0.2-base. Each job is one
# tools/rig_queue.sh line; GPU jobs never run outside the queue. Do not wait at the terminal:
# the queue serialises them. A failed job becomes a fix task (post the queue JSON + log).
#
# Set before running:
#   VEGAJET_MODEL_PATH  the Ornith model file
#   VEGAJET_ROCM_PATH   the TheRock / ROCm 7.12 prefix (qualified toolchain)
set -euo pipefail
: "${VEGAJET_MODEL_PATH:?set VEGAJET_MODEL_PATH}" "${VEGAJET_ROCM_PATH:?set VEGAJET_ROCM_PATH}"
DAY=$(date +%F)
B=build/gpu-gfx906
G=rig-results/golden/$DAY
L=$G/layers
mkdir -p "$L"

# J0 build (no GPU access). Pass: exit 0, hsaco gate clean (0 B spill/scratch).
cmake --preset gpu-gfx906 -DVEGAJET_ROCM_PATH="$VEGAJET_ROCM_PATH"
cmake --build --preset gpu-gfx906 --target vegajet vegajet_hsacos vegajet_layer_test test_universal_vm_gpu

# J1 golden references (VJ-105): doctor, hw_profile, perf, 32-token code parity, logits + manifest.
# Pass: manifest.json written, every step rc 0. Later checks compare against these files.
python3 tools/golden_capture.py --model "$VEGAJET_MODEL_PATH" --vegajet "$B/vegajet" --cards 0 --priority 0 --out "$G"

# J2 baseline gate on the frozen oracle, TP 1,2,3 (whole rig). Pass: 32/32 code + 129/129 spec parity,
# 0 B spill, 0 UE/DE, throughput recorded as the golden baseline.
tools/rig_queue.sh --rig --priority 0 --label VJ-204-baseline -- \
    python3 tools/ci_regression.py --gpu-matrix 1,2,3 --model "$VEGAJET_MODEL_PATH" --vegajet "$B/vegajet" --out-dir "$G/gpu-matrix"

# J3 Ornith layer dumps from the frozen oracle (L0 GDN+MoE, first GQA layer, warm position 64).
# Pass: $L/manifest.txt plus m<M>_<tag>.bin and weights/*.bin exist.
tools/rig_queue.sh --rig --priority 0 --label VJ-204-dump -- \
    "$B/vegajet" bench "$VEGAJET_MODEL_PATH" --dump-golden-layers "$L"

# J4 per-stage kernel microtest against the dumps (1 card). Pass: every stage/M reports match in the JSON.
tools/rig_queue.sh --cards 0 --priority 0 --label VJ-204-layer -- \
    "$B/vegajet_layer_test" --golden-dir "$L" --stage all --m 1,5,16,128,512 --json

# J5 universal VM smoke on GPU (1 card). Pass: exit 0.
tools/rig_queue.sh --cards 0 --priority 0 --label VJ-204-vm -- \
    "$B/test_universal_vm_gpu" "$B/hsaco/vj_universal_vm.hsaco" "$B/hsaco/vj_kfd_base.hsaco"

# J6 (CPU, no queue) IR replay of the dumps. Needs the Ornith capture adapter (task VJ-204-capture-adapter):
# the J3 files hold packed Q4/IQ2/DOT8/F16 planes, not the dense F32 replay format. When it lands:
#   build-lane/vj_ir_replay ornith "$L" tolerance 1e-5 1e-5     # then: exact
# Copy $L (without weights if size is a problem) back for the CPU agents; it stays out of git.
echo "J0-J5 queued/finished. Send $G (queue JSON, logs, manifest.json) back for J6."
