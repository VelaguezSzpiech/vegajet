#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run from the repository root on the rig AFTER the KFD lane supplies the
# qualifier. There is no existing register-borrowed-arena/SDMA runtime API here.
# VJ208_RIG_HARNESS must be an executable that implements the modes below using
# CpuRingBackend registration/unregistration + synchronous return_copy hooks.
# It must refuse missing real SDMA/registration support, never use memcpy as SDMA.
set -euo pipefail
: "${VJ208_RIG_HARNESS:?provide the approved KFD/SDMA qualifier executable}"
: "${VJ208_GOLDEN:?provide the same-rig golden measurement artifact}"
[[ -x "$VJ208_RIG_HARNESS" && -r "$VJ208_GOLDEN" ]] || exit 2

# Pass: build the real CPU backend and scalar/SIMD fixture tests, no GPU access.
tools/rig_queue.sh --cards 0 --label VJ-208 -- cmake -S . -B build-vj208-rig -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
# Pass: all requested targets build; never build the whole project.
tools/rig_queue.sh --cards 0 --label VJ-208 -- cmake --build build-vj208-rig --target test_cpu_ring_backend test_cold_unpack vj_cold_bench -j2
# Pass: both CPU tests pass, report unavailable ISA explicitly, no GPU parity claim.
tools/rig_queue.sh --cards 0 --label VJ-208 -- ctest --test-dir build-vj208-rig -R '^(cpu_ring_backend|cold_unpack)$' --output-on-failure
# Pass: report compressed-weight and weight+activation GB/s (CPU/cache, NOT SDMA).
tools/rig_queue.sh --cards 0 --label VJ-208 -- build-vj208-rig/vj_cold_bench
# Qualifier mode contract: once-only KFD USERPTR registration of this backend's
# pinned arena, 10,000 full FFNs, >=2 wraps, forced Busy, copy failure, no reuse
# before terminal SDMA completion, returned Q4_K/Q8_0/Q4_0 vs scalar oracle.
# Save registration/queue completion receipts and returned-vector error maxima;
# retain 4-MiB chunk cap, no submission-only success, zero UE/DE ECC deltas.
tools/rig_queue.sh --cards 0 --label VJ-208 -- env VJ208_MODE=kfd-sdma VJ208_REQUESTS=10000 "$VJ208_RIG_HARNESS"
# Qualifier mode contract: same card/model/ISA/bytes/warmup as golden; record
# activation D2H, FFN, real SDMA return GB/s and end-to-end rate separately.
# Pass: compare to VJ208_GOLDEN; <=1% end-to-end regression, plan prediction within
# +/-10%, scalar returned vectors within cold FFN bound, unchanged 129/129 strict
# parity on the proven path, zero UE/DE ECC deltas. Emit actual receipts/JSON,
# never infer bandwidth or parity from the host-only benchmark above.
tools/rig_queue.sh --cards 0 --label VJ-208 -- env VJ208_MODE=golden-perf VJ208_GOLDEN="$VJ208_GOLDEN" "$VJ208_RIG_HARNESS"
