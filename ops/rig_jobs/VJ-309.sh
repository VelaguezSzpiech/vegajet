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
#   * the RADV ICD must be visible to the queue process; `vulkaninfo --summary` on the rig must list
#     "RADV VEGA10 (Radeon VII)" or "RADV MI50" and a subgroup size of 64.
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

# Job 1 -- reference card (Radeon VII, gfx906 / Vega 10): the RADV oracle run.
# Pass: exit 0 with "ok: 5 kernels match ir/cpu.cpp" and a RADV device line (see the header).
tools/rig_queue.sh --cards 0 --label vj309-oracle-card0 -- "$ORACLE"

# Job 2 -- second card (MI50, same ISA): the same oracles must pass unchanged. A failure on only one
# of the two cards is a driver/queue artefact, not a kernel error, and must be recorded as such.
# Pass: exit 0 with "ok: 5 kernels match ir/cpu.cpp" and an MI50 device line.
tools/rig_queue.sh --cards 1 --label vj309-oracle-card1 -- "$ORACLE"

# Dense decoder jobs -- full prefill, five cached decode steps, Q4 planner formats.
# Pass: rc=0, "ok: Vulkan dense decoder suite passed", RADV device, 0 UE/DE (not lavapipe).
tools/rig_queue.sh --cards 0 --label vj309-dense-card0 -- "$DENSE"
# Pass: same dense parity suite on MI50; attach device line and queue JSON.
tools/rig_queue.sh --cards 1 --label vj309-dense-card1 -- "$DENSE"

# Job 3 -- capability record for the VJ-310 qualification file (device name, driver version, api
# version, push-constant and storage-buffer limits that the backend asserts at init).
# Pass: the command exits 0 and the captured summary names a RADV gfx906 device.
tools/rig_queue.sh --cards 0 --label vj309-caps -- sh -c 'vulkaninfo --summary >&2'
