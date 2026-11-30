#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
mode=${1:-userptr}
case "$mode" in userptr|bar) ;; *) printf 'usage: %s [userptr|bar]\n' "$0" >&2; exit 2 ;; esac
# Build first on the rig: cmake --build build-gpu -j2 --target vj211_rig
# Set VEGAJET_HSACO_DIR to the existing audited code-object directory.
# Small-BAR host precondition: owner verifies actual aperture < VRAM and no
# automatic BAR fallback. Do NOT disable BAR or alter driver/firmware here.
# Lock enough host memory for runtime allocations plus the 8 MiB staging ring.
# Pass: USERPTR 1 GiB H2D/D2H bit-exact PASS; measured bandwidth; no new kernel
# errors, GPU faults, resets, timeouts, or RAS errors. Permission failure is failure.
# Rig wrapper captures ECC deltas. Preserve its JSON and review all RAS blocks.
if [[ "$mode" == userptr ]]; then
tools/rig_queue.sh --cards 0 --label VJ-211 -- bash -ec '
    test "${VJ211_SMALL_BAR_CONFIRMED:-0}" = 1
    start=$(date --iso-8601=seconds)
    VJ_GPU_DEVICES=0 build-gpu/vj211_rig --rig-userptr
    errors=$(dmesg --since "$start" --level err,crit,alert,emerg)
    test -z "$errors"
    messages=$(dmesg --since "$start")
    ! grep -Ei "(amdgpu|kfd).*(fault|reset|timeout|RAS.*error)" <<< "$messages"
'
# BAR baseline, on an owner-selected sufficiently large aperture (possibly a
# separate host/run; never change configuration). Fail if full BO mmap unavailable.
# Pass: BAR 1 GiB bit-exact PASS; measured H2D/D2H GiB/s; dmesg clean. Compare
# against USERPTR with identical card, clocks, workload and host topology before
# interpreting bandwidth. Different hosts are descriptive, not a regression gate.
else
tools/rig_queue.sh --cards 0 --label VJ-211-BAR -- bash -ec '
    test "${VJ211_BAR_BASELINE_CONFIRMED:-0}" = 1
    start=$(date --iso-8601=seconds)
    VJ_GPU_DEVICES=0 build-gpu/vj211_rig --rig-bar
    errors=$(dmesg --since "$start" --level err,crit,alert,emerg)
    test -z "$errors"
    messages=$(dmesg --since "$start")
    ! grep -Ei "(amdgpu|kfd).*(fault|reset|timeout|RAS.*error)" <<< "$messages"
'
fi
