#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-220 — record the GPU half of the quickstart once on the 1-card lane.
#
# The quickstart's `<!-- run: gpu -->` blocks are the only part the container
# matrix cannot execute. This job list produces the numbers §6 of
# docs/QUICKSTART.md links to: the real `vegajet doctor` output and what one
# card actually does on the qualified Ornith model.
#
# Pass criterion for every job, checked after the queue returns:
#   * the rig_queue JSON line for the job has rc=0;
#   * doctor: 3 device checks PASS and 0 FAIL, and the output is pasted
#     verbatim into docs/QUICKSTART.md §3 (no editing of the verdict lines);
#   * bench: the scorecard has decode tok/s > 0 for the planned ctx and the
#     printed plan matches 2 x 32 GiB, TP=2, ctx 8192;
#   * run: `time -p` wall for a one-token completion at the recorded prompt
#     length is kept as the time-to-first-token datapoint. `serve <model-file>`
#     cannot produce it in this alpha (its GPU engine is unregistered, exit 3),
#     so TTFT is measured from `run -n 1`, prefill + one decode step.
#
# Preconditions: a GPU build ($VEGAJET_BIN), the model below, cards 0 and 1
# free. Start this queue after the correctness jobs.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
BIN=${VEGAJET_BIN:-$REPO/build/vegajet}
MODEL=${ORNITH_MODEL:-$REPO/models/ornith/ornith-122b-Q8.GGUF}
OUT=${RIG_RESULTS_DIR:-$REPO/rig-results/vj220}
PROMPT='Write one sentence about a desktop workstation with two Instinct cards.'

mkdir -p "$OUT"
cd "$REPO"

# Host half: the exact output the quickstart shows. Pass: rc=0, 0 FAIL.
tools/rig_queue.sh --cards 0 --priority 2 --timeout 600 --label VJ-220-doctor -- \
  sh -c "$BIN doctor > '$OUT/doctor.txt' 2>&1; cat '$OUT/doctor.txt'; exit 0"

# Execution half: TP=2 bench on the qualified model. Pass: rc=0, decode tok/s > 0.
tools/rig_queue.sh --cards 0,1 --priority 3 --timeout 3600 --label VJ-220-bench-tp2 -- \
  "$BIN" bench "$MODEL" --tp 2 --ctx 8192 --n-predict 32 --json-out "$OUT/bench-tp2.vjscore"

# Time-to-first-token: one token from a fixed prompt, wall measured by time(1).
tools/rig_queue.sh --cards 0,1 --priority 3 --timeout 1800 --label VJ-220-ttft -- \
  sh -c "time -p '$BIN' run '$MODEL' --tp 2 --ctx 8192 -n 1 --prompt '$PROMPT' >'$OUT/ttft.txt' 2>&1"
