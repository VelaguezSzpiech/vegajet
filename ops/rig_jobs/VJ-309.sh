#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-309 rig job list -- kernel oracles plus full synthetic dense decoder IR/cache parity.
#
# The CPU/lavapipe half of VJ-309 is covered by CI (.github/workflows/vulkan.yml). These jobs are the
# RADV half: the same oracles on the reference gfx906 cards through the real AMD driver, which is the
# only place wave64 behaviour, the descriptor/push-constant limits and the driver's SPIR-V front end
# are exercised.
#
# Preconditions:
#   * build once with the Vulkan backend on, from this checkout:
#       cmake -S . -B build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release \
#             -DVEGAJET_CPU_ONLY=OFF -DVEGAJET_VULKAN=ON -DVEGAJET_GFX_ARCH=gfx906
#       cmake --build build-vk -j2 --target test_vk_ops test_vk_dense
#     (VEGAJET_CPU_ONLY=OFF is not required by the Vulkan backend itself; it builds the KFD side too
#      so the RADV and KFD token comparisons in VJ-310 can use one binary tree.)
#     Override the build directory with VJ309_BUILD=/path/to/build-vk.
#   * the RADV ICD must be visible to the queue process; `vulkaninfo --summary` on the rig must list a
#     gfx906 device -- the MI50 reports "AMD Instinct MI50/MI60 (RADV VEGA20)", a Radeon VII reports
#     "RADV VEGA10 (Radeon VII)", older drivers say "RADV MI50" -- and a subgroup size of 64.
#   * rig_queue picks the KFD card (--cards) and the matching VEGAJET_CARD_MASK; it does NOT pick a
#     Vulkan device. Each job below therefore exports VJ_VK_DEVICE for the binary it runs: card0 jobs
#     'RADV#0', card1 jobs 'RADV#1' (the N-th device whose name contains RADV, case-insensitive).
#     This matters because the rig enumerates NVIDIA GeForce RTX 3070 -- a discrete display card --
#     ahead of the MI50s, so the backend's default "first discrete device" is the NVIDIA card and a
#     job labelled card0/card1 would otherwise run on it, both jobs on the same device. A
#     VJ_VK_DEVICE that matches nothing makes the binary skip (exit 77) instead of falling back.
#
# Pass criterion for every job below, checked after the queue returns:
#   * the job exits 0 and its output ends with "ok: 5 kernels match ir/cpu.cpp" -- a SKIP line
#     ("no Vulkan ICD", "no SPIR-V embedded") is a FAILED job, not a pass;
#   * the printed device line names a RADV gfx906 device, not llvmpipe (a lavapipe result on the rig
#     means VK_ICD_FILENAMES was forced and does not qualify);
#   * the rig_queue JSON line for the job has rc=0 and 0 UE / 0 DE on all six RAS blocks (a GPU page
#     fault during a compute dispatch shows up as a UE, not as a wrong number);
#   * kernels that disagree with ir/cpu.cpp are reported as "element i actual=... expected=..." --
#     the message names the operand, so attach it to the queue JSON verbatim.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
BUILD=${VJ309_BUILD:-$REPO/build-vk}
ORACLE=$BUILD/test_vk_ops
DENSE=$BUILD/test_vk_dense

if [[ ! -x $ORACLE || ! -x $DENSE ]]; then
    echo "STOP: $ORACLE is not built. Configure with -DVEGAJET_VULKAN=ON (see the header) first." >&2
    exit 2
fi

cd "$REPO"

# Job 1 -- first RADV gfx906 device (Radeon VII on the reference box, first MI50 here): the RADV
# oracle run. VJ_VK_DEVICE is exported into the queued command, not into this shell.
# Pass: exit 0 with "ok: 5 kernels match ir/cpu.cpp" and a RADV device line (see the header).
tools/rig_queue.sh --cards 0 --label vj309-oracle-card0 -- \
    env VJ_VK_DEVICE='RADV#0' "$ORACLE"

# Job 2 -- second RADV gfx906 device (MI50, same ISA): the same oracles must pass unchanged. A failure
# on only one of the two cards is a driver/queue artefact, not a kernel error, and must be recorded as
# such.
# Pass: exit 0 with "ok: 5 kernels match ir/cpu.cpp" and an MI50 device line.
tools/rig_queue.sh --cards 1 --label vj309-oracle-card1 -- \
    env VJ_VK_DEVICE='RADV#1' "$ORACLE"

# Dense decoder jobs -- full prefill, five cached decode steps, Q4 planner formats.
# Pass: rc=0, "ok: Vulkan dense decoder suite passed", RADV device, 0 UE/DE (not lavapipe).
tools/rig_queue.sh --cards 0 --label vj309-dense-card0 -- \
    env VJ_VK_DEVICE='RADV#0' "$DENSE"
# Pass: same dense parity suite on the second RADV device; attach device line and queue JSON.
tools/rig_queue.sh --cards 1 --label vj309-dense-card1 -- \
    env VJ_VK_DEVICE='RADV#1' "$DENSE"

# Job 3 -- capability record for the VJ-310 qualification file (device name, driver version, api
# version, push-constant and storage-buffer limits that the backend asserts at init).
# Pass: the command exits 0 and the captured summary names a RADV gfx906 device.
tools/rig_queue.sh --cards 0 --label vj309-caps -- \
    env VJ_VK_DEVICE='RADV#0' sh -c 'vulkaninfo --summary >&2'
