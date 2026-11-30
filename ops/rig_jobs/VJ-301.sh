#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Future physical-bridge qualification. Every runner is a direct command, not a
# rig_queue/golden_capture wrapper (never nest rig reservations).
set -euo pipefail
: "${RIG_CARDS:?comma-separated participating card ordinals, ascending}"
: "${XGMI_CARD_COUNT:?number of participating cards}"
: "${XGMI_LINK_BIN:=build-lane/vj_xgmi_links}"
# Pass: links present on the selected card group; 77 means bridge absent/skip.
# RIG_N_CARDS must cover the highest selected ordinal (queue default is three).
tools/rig_queue.sh --cards "$RIG_CARDS" --label VJ-301-links -- "$XGMI_LINK_BIN" / "$XGMI_CARD_COUNT"
: "${XGMI_PARITY_JOB:?executable 129-token reference parity runner required}"
: "${XGMI_SOAK_JOB:?executable ten-minute soak and six-block ECC runner required}"
: "${XGMI_PERF_JOB:?executable same-card PCIe/XGMI comparison runner required}"
: "${PCIE_GOLDEN:?approved same-card PCIe golden artifact required}"
export PCIE_GOLDEN XGMI_CARD_COUNT
# Pass: 129/129 exact reference tokens; CPU collective oracle; 0 B private segment.
tools/rig_queue.sh --cards "$RIG_CARDS" --label VJ-301-parity -- "$XGMI_PARITY_JOB"
# Pass: >=600 seconds, zero UE/DE delta in all six RAS blocks; sanitized evidence.
tools/rig_queue.sh --cards "$RIG_CARDS" --label VJ-301-soak -- "$XGMI_SOAK_JOB"
# Pass: bandwidth and AR latency size sweep against approved same-card PCIe
# golden, no >1% end-to-end regression; three-card raw target >205 tok/s is
# measured separately, never inferred from link width or extrapolated from CPU.
tools/rig_queue.sh --cards "$RIG_CARDS" --label VJ-301-performance -- "$XGMI_PERF_JOB"
