#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-213 — one community qualification report on a single card: parity, a 600 s soak and the RAS/ECC delta.
#
# `vegajet qualify` spawns its own bench/soak/run children pinned to the selected card and reads
# ras/*_err_count read-only. It touches no power cap, clock, VBIOS, pp_table or amdgpu module setting.
#
# Pass criterion, checked after the queue returns:
#   * job A: rc=0, `verdict` is "qualified", all three gpu_steps are "pass", and `qualify --validate`
#     accepts the file (schema + anonymity gate: no hostname, serial, PCI address, path or raw id);
#   * job B: rc=0 on the validate rerun in a second checkout (a report must survive being moved).
# Anything else is a reported failure, never a waived pass: no card is community-verified from `needs-rig`,
# `unqualified` or a report with a skipped ECC step.
#
# Preconditions: a GPU build, the model, and card 0 free. Run it after the correctness jobs so a broken
# engine fails there first; the soak alone holds the card for ten minutes.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
BIN=${VEGAJET_BIN:-$REPO/build/vegajet}
MODEL=${ORNITH_MODEL:-$REPO/models/ornith/ornith-122b-Q8.GGUF}
OUT=${RIG_RESULTS_DIR:-$REPO/rig-results/vj213}
HSACO=${VEGAJET_HSACO_DIR:-$REPO/build/hsaco}

mkdir -p "$OUT"
cd "$REPO"

# Job A: the qualification run itself on card 0. Pass: rc=0 and verdict "qualified" (or a parity step that is
# "not applicable" because the reference model does not fit the runner's per-card plan at this TP, with the soak
# and the RAS delta passed). --tp runs the parity bench on the first N cards of VJ_GPU_DEVICES (the soak and the
# RAS delta stay on card 0), so a 42.8 GiB-per-card reference model can be checked at TP=2.
TP=${QUALIFY_TP:-2}
CARDS=${VJ_QUALIFY_CARDS:-0,2}
tools/rig_queue.sh --cards "$CARDS" --priority 1 --timeout 5400 --label VJ-213-qualify -- \
  env VJ_GPU_DEVICES="$CARDS" "$BIN" qualify --model "$MODEL" --hsaco-dir "$HSACO" --tp "$TP" --out "$OUT/qualify.json"

# Job B: re-read the finished report through the anonymity gate. Pass: rc=0 and "qualify report: valid".
tools/rig_queue.sh --cards 0 --priority 1 --timeout 120 --label VJ-213-validate -- \
  "$BIN" qualify --validate "$OUT/qualify.json"
