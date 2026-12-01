#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Future bridge jobs, not CPU evidence. Run from repository root with bash.
# External hardware runners must be installed after the KfdOps runtime adapter.
set -euo pipefail
: "${RIG_CARDS:?comma-separated participating card ordinals, ascending}"
: "${XGMI_CARD_COUNT:?number of participating cards}"
: "${XGMI_LINK_BIN:=build-lane/vj_xgmi_links}"
# Pass: directed enabled XGMI cycle in a same-ISA hive, expected count, no warnings.
# No bridge exits 77 (skip), NOT success. Read-only probe selects card ordinals
# from VEGAJET_CARD_MASK set by rig_queue; --cards is a list, not a count.
tools/rig_queue.sh --cards "$RIG_CARDS" --label VJ-300-links -- "$XGMI_LINK_BIN" / "$XGMI_CARD_COUNT"
: "${XGMI_BANDWIDTH_JOB:?executable multi-GPU mapping and bandwidth runner required}"
: "${XGMI_AR_JOB:?executable all-reduce latency and correctness runner required}"
: "${PCIE_GOLDEN:?approved same-card PCIe baseline artifact required}"
export PCIE_GOLDEN XGMI_CARD_COUNT
# Pass: map/unmap success for every peer; measured bidirectional GB/s and transfer
# size sweep recorded; no host dereference of GPU VAs; zero UE/DE in six RAS blocks.
tools/rig_queue.sh --cards "$RIG_CARDS" --label VJ-300-bandwidth -- "$XGMI_BANDWIDTH_JOB"
# Pass: f32/f16 sum oracle parity, uneven/empty chunks, repeated rounds, no scratch
# spill, AR p50/p99 latency vs PCIe golden; >1% regression requires owner approval.
tools/rig_queue.sh --cards "$RIG_CARDS" --label VJ-300-allreduce -- "$XGMI_AR_JOB"
