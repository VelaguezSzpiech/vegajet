#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-402 — disaggregated prefill/decode + radix prefix cache.
#
# Pass criterion for every job, checked after the queue returns:
#   * the rig_queue JSON line for the job has rc=0;
#   * the CPU job prints "100% tests passed" and the two "ok" summaries (test_kv_ship, test_scheduler_remote).
#
# Two-node GPU run (later, second box of the same platform class). BLOCKED until `vegajet serve` grows the peer
# endpoint described in docs/archive/plan/TECH_PHASE_D.md §4.10 (next step): the role split, the 48 B manifest, the page
# shipping and the decode-node import all exist and are CPU-tested, but no flag makes a serving node ship KV yet.
# When it lands, run these two jobs on the two boxes at the same time (same model, same --ctx/--tp) and compare
# against a single-node run: pass = every request completes on the pair, decode tokens/second within 5% of the
# single-node decode rate, and TTFT at a 32 K prompt at most the single-node prefill time + the ship time reported
# by the prefill node's /metrics.
#
# Prefill box:
#   tools/rig_queue.sh --cards 0,1 --priority 3 --timeout 1800 --label VJ-402-prefill -- \
#     vegajet serve "$VEGAJET_MODEL_PATH" --role prefill --slots 4 --ctx 32768 \
#                     --kv-ship prefill --kv-peer DECODE_BOX:9119
# Decode box:
#   tools/rig_queue.sh --cards 0,1 --priority 3 --timeout 1800 --label VJ-402-decode -- \
#     vegajet serve "$VEGAJET_MODEL_PATH" --role decode --slots 4 --ctx 32768 \
#                     --kv-ship decode --kv-blocks 2048
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
cd "$REPO"

# CPU half on the rig CPU (the rig build dir is $REPO/build): role split, manifest validation, shipping over the
# loopback link, decode-node import, suffix-only reuse, corruption, backpressure, and the scheduler regression.
tools/rig_queue.sh --cards 0 --priority 2 --timeout 600 --label VJ-402-cpu -- \
  ctest --test-dir "$REPO/build" -R '^(test_kv_ship|test_scheduler_remote|test_request_scheduler)$' \
        --output-on-failure
