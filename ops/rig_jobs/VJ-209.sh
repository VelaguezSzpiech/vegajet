#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Deferred qualification, NOT an implemented schema-2 GPU harness.
# Prerequisites: checked real-file adapter, schema-2 GPU binding, concrete
# OffloadBackend integration and measured score/traffic input. Do not run CPU
# fake-backend tests and report them as GPU parity or capacity qualification.
set -euo pipefail
: "${VJ209_ORNITH_JOB:?set executable schema-2 Ornith AutoCut qualification job}"
: "${VJ209_QWEN3_JOB:?set executable schema-2 Qwen3-MoE AutoCut qualification job}"
for job in "$VJ209_ORNITH_JOB" "$VJ209_QWEN3_JOB"; do
    [[ -x "$job" ]] || { printf 'Missing AutoCut qualification executable: %s\n' "$job" >&2; exit 2; }
done
# Each job: fully hot / forced cold / pruned+cold / infeasible refusal /
# explicit capacity opt-in; two MEASURED RAM bandwidth settings, prefill/decode,
# identical token/position inputs. Preserve original IDs and normalization.
# Pass: cold-vs-hot full logits max_abs <=1e-5; masked-vs-independent-mask
# logits cosine >=0.9999 per position; finite logits; deterministic repeats;
# strict score ratio >=0.98, KLD <=0.02, task loss <=4pt and speed >=0.90.
# Record source/quant/calibration hashes and selected IDs. Capacity mode must
# never silently cut or waive numerical/memory bounds; refusals explain why.
# Also require 0 B spills, 0 UE/DE ECC deltas, no >1% unexplained regression.
# --cards selects device indices, not a count: 0 is the first single card.
tools/rig_queue.sh --cards 0 --label VJ-209-ornith -- "$VJ209_ORNITH_JOB"
tools/rig_queue.sh --cards 0 --label VJ-209-qwen3 -- "$VJ209_QWEN3_JOB"
