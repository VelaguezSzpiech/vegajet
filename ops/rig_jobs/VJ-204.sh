#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-204 rig job list (critical path: Ornith on the universal IR, bit-exact vs the frozen oracle).
# Superseded for runs by ops/rig_jobs/MANUAL_RUN.sh (one sitting, all GPU checks). Kept as the VJ-204 spec.
#
# The ONLY things you set:
#   export VEGAJET_MODEL_PATH=<the Ornith model file>
#   export VEGAJET_ROCM_PATH=<the TheRock / ROCm 7.12 prefix>
# Optional: VEGAJET_RESULTS_ROOT (default /data/vegajet).
#
# Run from a checkout of sprint/v0.2-base, in tmux:
#   tmux new -s vj204 'bash ops/rig_jobs/VJ-204.sh 2>&1 | tee vj204.log'
# It stops at the first failure, never uses sudo, never kills processes, and never touches power,
# clocks, VBIOS or amdgpu settings. Results go back as the tarball printed at the end, NEVER via git
# (the queue JSON contains local paths).
set -euo pipefail
: "${VEGAJET_MODEL_PATH:?set VEGAJET_MODEL_PATH}" "${VEGAJET_ROCM_PATH:?set VEGAJET_ROCM_PATH}"

LOCK_DIR=/var/lock/vegajet
if [[ ! -d $LOCK_DIR || ! -w $LOCK_DIR ]]; then
    echo "STOP: $LOCK_DIR is missing or not writable. Run once, then start this script again:" >&2
    echo "  sudo mkdir -p $LOCK_DIR && sudo chown $(id -un) $LOCK_DIR" >&2
    exit 2
fi

DAY=$(date +%F)
B=build/gpu-gfx906
RESULTS="${VEGAJET_RESULTS_ROOT:-/data/vegajet}/rig-results"
G=$RESULTS/golden/$DAY
L=$G/layers
mkdir -p "$L"

# J0 build (no GPU access). Pass: exit 0, hsaco gate clean (0 B spill/scratch).
cmake --preset gpu-gfx906 -DVEGAJET_ROCM_PATH="$VEGAJET_ROCM_PATH"
cmake --build --preset gpu-gfx906 --target vegajet vegajet_hsacos vegajet_layer_test test_universal_vm_gpu test_ir_gpu_bind

# J1 golden references (VJ-105): doctor, hw_profile, perf, 32-token code parity, logits + manifest.
# Pass: manifest.json written, every step rc 0. Later checks compare against these files.
python3 tools/golden_capture.py --model "$VEGAJET_MODEL_PATH" --vegajet "$B/vegajet" --cards 0 --priority 0 --out "$G"

# J2 baseline gate on the frozen oracle, TP 1,2,3 (whole rig). Pass: 32/32 code + 129/129 spec parity,
# 0 B spill, 0 UE/DE, throughput recorded as the golden baseline.
# First: nothing outside our queue may hold /dev/kfd (the queue holds no handle between jobs).
command -v fuser >/dev/null || { echo "STOP: fuser not found (package psmisc); cannot check /dev/kfd users" >&2; exit 3; }
holders=$(fuser /dev/kfd 2>/dev/null | tr -s ' ' || true)
if [[ -n ${holders// /} ]]; then
    echo "STOP: /dev/kfd is in use by PID(s):$holders" >&2
    ps -o pid,user,etime,cmd -p "$(echo $holders | tr ' ' ',')" >&2 || true
    echo "Not killing anything. Stop those processes yourself, then rerun." >&2
    exit 3
fi
tools/rig_queue.sh --rig --priority 0 --label VJ-204-baseline -- \
    python3 tools/ci_regression.py --gpu-matrix 1,2,3 --model "$VEGAJET_MODEL_PATH" --vegajet "$B/vegajet" --out-dir "$G/gpu-matrix"

# J3 Ornith layer dumps from the frozen oracle (L0 GDN+MoE, first GQA layer, warm position 64).
# Pass: $L/manifest.txt plus m<M>_<tag>.bin and weights/*.bin exist.
tools/rig_queue.sh --rig --priority 0 --label VJ-204-dump -- \
    "$B/vegajet" bench "$VEGAJET_MODEL_PATH" --dump-golden-layers "$L"
[[ -s $L/manifest.txt ]] || { echo "STOP: J3 wrote no $L/manifest.txt" >&2; exit 4; }

# J4 per-stage kernel microtest against the dumps (1 card). Pass: every stage/M reports match in the JSON.
tools/rig_queue.sh --cards 0 --priority 0 --label VJ-204-layer -- \
    "$B/vegajet_layer_test" --golden-dir "$L" --stage all --m 1,5,16,128,512 --json > "$G/layer_test.json"

# J5 universal VM smoke on GPU (1 card). Pass: exit 0.
tools/rig_queue.sh --cards 0 --priority 0 --label VJ-204-vm -- \
    "$B/test_universal_vm_gpu" "$B/hsaco/vj_universal_vm.hsaco" "$B/hsaco/vj_kfd_base.hsaco"

# J5a schema-2 memory plan + descriptors + KFD executor, tiny synthetic dense graph.
# Pass: finite FP32 logits max_abs_err <=1e-3 vs CPU on two invocations; 0 UE/DE.
# All-FP32 dense FFN plus dense transformer with explicit FP16 KV; no model.
# NOT full Ornith or TP parity.
tools/rig_queue.sh --cards 0 --priority 0 --label VJ-204-ir-bind -- \
    "$B/test_ir_gpu_bind" "$B/hsaco/vj_universal_vm.hsaco" "$B/hsaco/vj_kfd_base.hsaco"

# Pack the results without weights. Send the tarball back; never commit it.
TGZ=$RESULTS/vj204-results-$DAY.tgz
tar -C "$RESULTS" --exclude='*/weights/*' -czf "$TGZ" "golden/$DAY"
ls -l "$TGZ"
echo "DONE J0-J5. Send $TGZ back (not via git)."
# J6 (CPU side, no queue): run on the ORIGINAL complete capture, with weights.
# The J0-J5 tarball above deliberately EXCLUDES weights and cannot run J6 alone.
# Captured rank-zero subgraphs only, NOT full L0/L3 layers or GPU/TP parity.
# Pass (diagnostic): four captured boundaries per stage/M within stated tolerance;
# exact is an explicit stricter comparison, not a promise of GPU reduction order.
#   cmake --build build-lane --target vj_ir_replay -j2
#   for stage in attention moe; do
#     for m in 1 5 16 128 512; do
#       build-lane/vj_ir_replay ornith "$L" "$stage" "$m" tolerance 1e-5 1e-5
#       # Optional strict diagnostic: replace 'tolerance 1e-5 1e-5' with 'exact'.
#     done
#   done
# CLI ffn (L3 FFN) and gdn intentionally return 3 = unsupported, never PASS.
# CPU replay streams eight selected experts/token; large M is a slow diagnostic.
# Missing promoted/nonresident source planes fail closed; do not fabricate them.
# Full-layer trace-hook additions require the owner's approval; see VJ-204 doc.
