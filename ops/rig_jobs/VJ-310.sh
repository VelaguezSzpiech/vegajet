#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-310 rig job list -- Vulkan qualification record (RADV on gfx906 now, Windows driver later).
#
# VJ-310's acceptance is a *record*, not a test: tokens identical to the KFD backend at the same
# plan, decode >= 0.5 x KFD tok/s, and (Windows) no page faults / TDR in a 10-minute soak. The
# backend cannot report any of that before the end-to-end path lands (C309-6/C309-7: attn_decode,
# mm_q4_dot8_tiled, `--backend vulkan`). This script is therefore a guard: it queues nothing and
# exits non-zero until its prerequisites exist, so that a green VJ-310 entry cannot be produced by
# accident from an empty run.
#
# Prerequisites, in order:
#   1. build with -DVEGAJET_VULKAN=ON and CPU_ONLY=OFF (one tree for both backends);
#   2. $VEGAJET_MODEL_PATH -- the 129-token reference model used by the KFD baseline;
#   3. $V310_KFD_JSON -- the KFD baseline run (tp 1) the Vulkan run is compared against;
#   4. $V310_BENCH -- the Vulkan bench binary that C309-4..C309-7 introduce (vk_bench / a
#      `vegajet bench --backend vulkan` build). Not in this branch yet.
#
# Pass criterion for every job, checked after the queue returns:
#   * token ids identical to $V310_KFD_JSON over the 129-token reference (no tolerance: a single
#     differing id fails the qualification);
#   * decode tok/s >= 50% of the KFD number recorded in $V310_KFD_JSON;
#   * the job's rig_queue JSON line has rc=0, 0 UE / 0 DE on all six RAS blocks, and (Windows) no TDR
#     event in the driver log during the run;
#   * the record names the driver version, the device, and whether
#     VK_KHR_shader_integer_dot_product was present -- the int-dot/IMAD selection is part of the
#     claim, and a claim that omits it cannot be compared with a later run.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
missing=0
for name in VEGAJET_MODEL_PATH V310_KFD_JSON V310_BENCH; do
    if [[ -z ${!name:-} ]]; then
        echo "missing: $name" >&2
        missing=1
    fi
done
if (( missing )); then
    echo "STOP: VJ-310 has nothing to queue yet -- see the prerequisite list in this file." >&2
    echo "      The Vulkan end-to-end path (C309-6/C309-7) and its bench binary are not in this branch:" >&2
    echo "      VJ-309 has synthetic dense IR parity, not a model-backed e2e bench or native Windows engine." >&2
    exit 2
fi

cd "$REPO"

# Job 1 -- Vulkan decode, single card, 20 repeats (the number VJ-310's record quotes).
# Pass: identical token ids to $V310_KFD_JSON and >= 0.5 x its tok/s (see the header).
tools/rig_queue.sh --cards 0 --label vk-e2e -- \
    "$V310_BENCH" bench "$VEGAJET_MODEL_PATH" --backend vulkan --tp 1 --repeat 20 \
    --json-out results/vk.json --reference "$V310_KFD_JSON"

# Job 2 -- 10-minute soak (the Windows half of the criterion, repeated on RADV so the same claim is
# backed on the reference driver): no page fault, no TDR, no non-zero rc.
# Pass: the queue JSON line has rc=0, 0 UE / 0 DE, and the run holds tok/s within 5% of job 1.
tools/rig_queue.sh --cards 0 --timeout 900 --label vk-soak -- \
    "$V310_BENCH" bench "$VEGAJET_MODEL_PATH" --backend vulkan --tp 1 \
    --json-out results/vk-soak.json --duration 600
