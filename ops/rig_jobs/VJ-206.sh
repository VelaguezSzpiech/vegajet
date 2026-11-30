#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-206 — measured quality curves q(p) for AutoCut.
#   * Ornith-122B: night run, 3 cards (whole model resident).
#   * Qwen3-30B-A3B and gpt-oss-120b: 1-card day runs.
# One rig_queue.sh line per job. Each curve is 3 screens (100 items) + 1 full run
# in the [0, p_max] candidate range.
#
# Pass criterion for every job, checked after the queue returns:
#   * `vegajet_score.py curve` exits 0 → q(chosen_p) >= 0.98 (and mean KLD <= 0.02
#     when a KLD dump is configured);
#   * `vegajet_score.py validate` exits 0 and prints screens=3 full=1;
#   * provenance.runs has exactly 4 entries — no prune fraction measured twice;
#   * |gate.prediction_error| <= 0.005: the full run confirms the screen curve;
#   * the rig_queue JSON line for the job has rc=0 and the job shows 0 UE / 0 DE
#     ECC delta across all 6 RAS blocks;
#   * chosen_p > 0 on at least one model. Until `serve` honours VJ_AUTOCUT_P
#     (AutoCut load-time pruning) every point measures the unpruned model, the
#     curve is flat at q = 1 and the gate passes trivially — a flat result means
#     the launcher gap, not a good model.
#
# KLD budget (optional): serve must expose per-p logprobs (VJ-203 route) before
# `--kld-ref` / `--kld-cmd` can run per point — a separate bench process cannot
# hold the card while the driver's server is up inside the same queue slot.
#
# Preconditions: built $VEGAJET_BIN, model files below, the required card count
# free. Run the Ornith line in the nightly queue, after the correctness jobs.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
OUT=${RIG_CURVES:-$REPO/rig-results/curves}
BIN=${VEGAJET_BIN:-$REPO/build/vegajet}
ORNITH_MODEL=${ORNITH_MODEL:-$REPO/models/ornith/ornith-122b-Q8.GGUF}
QWEN_MODEL=${QWEN_MODEL:-$REPO/models/qwen3-30b-a3b-Q8.GGUF}
GPTOSS_MODEL=${GPTOSS_MODEL:-$REPO/models/gpt-oss-120b-Q8.GGUF}

mkdir -p "$OUT"
cd "$REPO"

# Night: Ornith-122B on 3 cards. Pass: gate.pass=true, chosen_p > 0, 4 runs.
tools/rig_queue.sh --cards 0,1,2 --priority 1 --timeout 14400 --label VJ-206-ornith -- \
  python3 tools/vegajet_score.py curve \
    --launcher "$BIN serve --model $ORNITH_MODEL --ctx 8192 --port {port}" \
    --model ornith-122b --rig mi50x3 --cards 3 \
    --p-max 50 --min-q 0.98 --max-kld 0.02 \
    --out "$OUT/ornith-122b.vjscore"

# Day: Qwen3-30B-A3B on 1 card. Pass: gate.pass=true, chosen_p > 0, 4 runs.
tools/rig_queue.sh --cards 0 --priority 2 --timeout 10800 --label VJ-206-qwen3-30b-a3b -- \
  python3 tools/vegajet_score.py curve \
    --launcher "$BIN serve --model $QWEN_MODEL --ctx 8192 --port {port}" \
    --model qwen3-30b-a3b --rig mi50x1 --cards 1 \
    --p-max 50 --min-q 0.98 --max-kld 0.02 \
    --out "$OUT/qwen3-30b-a3b.vjscore"

# Day: gpt-oss-120b on 1 card. Pass: gate.pass=true, chosen_p > 0, 4 runs.
tools/rig_queue.sh --cards 1 --priority 2 --timeout 10800 --label VJ-206-gpt-oss-120b -- \
  python3 tools/vegajet_score.py curve \
    --launcher "$BIN serve --model $GPTOSS_MODEL --ctx 8192 --port {port}" \
    --model gpt-oss-120b --rig mi50x1 --cards 1 \
    --p-max 50 --min-q 0.98 --max-kld 0.02 \
    --out "$OUT/gpt-oss-120b.vjscore"

# Attach these three lines' output to the PR.
for curve in "$OUT/ornith-122b.vjscore" "$OUT/qwen3-30b-a3b.vjscore" "$OUT/gpt-oss-120b.vjscore"; do
  python3 tools/vegajet_score.py validate "$curve"
done
