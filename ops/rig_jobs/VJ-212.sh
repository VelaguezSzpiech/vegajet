#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-212 MI100 (gfx908) runtime checks for the upstream-clang code objects.
#
# None of this has been executed: there is no gfx908 card on the development host, and
# compilation plus the offline audit are the only evidence this branch can carry. Each line
# below queues one job through the single-owner wrapper; nothing here waits for a result.
#
# Preconditions for every job: a built GPU binary (./build/vegajet from the gpu-gfx908
# preset), HSACO_DIR pointing at the code objects to test (either the upstream-clang set from
# `cmake --preset hsaco-upstream-gfx908` or the qualified TheRock 7.12 set), an approved
# model, a golden capture directory, and at least one MI100 visible to KFD.
#
# Pass criteria, per job (a missing card or missing /dev/kfd is a skip, never a pass):
#   1. soak        exit 0, log contains "soak" completion and no "invalid code object",
#                  "private segment" or "VJ_ALLOW_SPILLS" line. This is what proves the
#                  loader accepted every object (core/hsaco_gate.cpp validate_load_no_spill).
#   2. gate+scan   vj_hsaco_gate and vj_isa_scan exit 0 for every .hsaco in HSACO_DIR.
#   3. parity      golden_compare reports an exact match for 129 decode tokens at TP=1.
#   4. mixed ISA   with an MI50 and an MI100 both visible, gpu_select must refuse the
#                  mixed-ISA TP group (non-zero exit, explicit refusal message).
HSACO_DIR=${HSACO_DIR:?set HSACO_DIR to the directory holding the .hsaco set under test}
MODEL=${MODEL:?set MODEL to an approved model path}
GOLDEN_DIR=${GOLDEN_DIR:?set GOLDEN_DIR to the golden capture for that model}
RIG_BIN=${RIG_BIN:-./build/vegajet}

tools/rig_queue.sh --cards 0 --timeout 1800 --label VJ-212-soak -- \
  "$RIG_BIN" soak --gpu 0 --seconds 600 --gib 12 --hsaco-dir "$HSACO_DIR"

tools/rig_queue.sh --cards 0 --timeout 600 --label VJ-212-gate -- bash -c '
set -euo pipefail
shopt -s nullglob
objs=("$1"/*.hsaco)
[ ${#objs[@]} -gt 0 ] || { echo "no code objects in $1: skip is not a pass"; exit 3; }
./build-lane/vj_hsaco_gate "${objs[@]}"
./build-lane/vj_isa_scan "${objs[@]}"
' _ "$HSACO_DIR"

tools/rig_queue.sh --cards 0 --timeout 1800 --label VJ-212-parity -- \
  python3 tools/golden_capture.py --model "$MODEL" --vegajet "$RIG_BIN" \
  --tp 1 --cards 0 --decode-tokens 129 --out rig-results/vj212-candidate

tools/rig_queue.sh --cards 0 --timeout 600 --label VJ-212-parity-compare -- \
  python3 tools/golden_compare.py "$GOLDEN_DIR" rig-results/vj212-candidate

# Mixed-ISA refusal: expected to FAIL (non-zero) with an explicit message, so the wrapper is
# invoked under `!` only after the refusal text is checked by hand in the job log.
tools/rig_queue.sh --cards 0,1 --timeout 600 --label VJ-212-mixed-isa -- bash -c '
set -euo pipefail
out=$("$1" doctor --gpu 0 --gpu 1 2>&1 || true)
printf "%s\n" "$out"
grep -qi "mixed isa\|refus" <<<"$out" || { echo "no explicit mixed-ISA refusal: fail"; exit 1; }
' _ "$RIG_BIN"
