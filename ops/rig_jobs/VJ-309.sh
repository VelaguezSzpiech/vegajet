#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-309 rig job list -- the Vulkan backend through the CLI (vegajet vk-smoke / bench --backend vulkan).
#
# The CPU/lavapipe half of VJ-309 stays covered by CI (.github/workflows/vulkan.yml) through the test
# binaries (test_vk_ops, test_vk_dense: the kernel oracles plus the full synthetic dense decoder IR/cache
# parity suite). These jobs are the RADV half, exercised through the shipped binary the way an operator
# or an agent reaches the backend:
#
#   vegajet features                                  the registry's runtime view: vulkan availability and why
#   vegajet vk-smoke --op <REGISTER>                   one register on this machine's Vulkan device
#   vegajet bench --backend vulkan --op <REGISTER>    the same path through the bench flag
#
# vk-smoke dispatches each register, compares it with the ir/cpu.cpp interpreter, dispatches it a second
# time on the same buffers and requires bitwise identity, so a job is correctness, not a number to
# compare. The dense decoder IR/cache parity (prefill, cached decode steps, Q4 planner formats) has no CLI
# register yet: it is still test_vk_dense in CI, and C309-6/-7 will bring it behind the runner.
#
# Preconditions:
#   * build once with the Vulkan backend on, from this checkout:
#       cmake -S . -B build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release \
#             -DVEGAJET_CPU_ONLY=OFF -DVEGAJET_VULKAN=ON -DVEGAJET_GFX_ARCH=gfx906
#       cmake --build build-vk -j2 --target vegajet
#     (VEGAJET_CPU_ONLY=OFF is not required by the Vulkan backend itself; it builds the KFD side too
#      so the RADV and KFD token comparisons in VJ-310 can use one binary tree.)
#     Override the build directory with VJ309_BUILD=/path/to/build-vk.
#   * the RADV ICD must be visible to the queue process; `vulkaninfo --summary` on the rig must list a
#     gfx906 device -- the MI50 reports "AMD Instinct MI50/MI60 (RADV VEGA20)", a Radeon VII reports
#     "RADV VEGA10 (Radeon VII)", older drivers say "RADV MI50" -- and a subgroup size of 64. A build
#     configured without a SPIR-V compiler embeds none, and every job then skips.
#   * rig_queue picks the KFD card (--cards) and the matching VEGAJET_CARD_MASK; it does NOT pick a
#     Vulkan device. Each job below therefore exports VJ_VK_DEVICE for the binary it runs: card0 jobs
#     'RADV#0', card1 jobs 'RADV#1' (the N-th device whose name contains RADV, case-insensitive).
#     This matters because the rig enumerates NVIDIA GeForce RTX 3070 -- a discrete display card --
#     ahead of the MI50s, so the backend's default "first discrete device" is the NVIDIA card and a
#     job labelled card0/card1 would otherwise run on it, both jobs on the same device. A
#     VJ_VK_DEVICE that matches nothing fails the job with the selection error; it never falls back.
#
# Pass criterion for every job below, checked after the queue returns:
#   * oracle jobs exit 0 and print "vk-smoke: ok: <register> matches ir/cpu.cpp and repeats bitwise" --
#     a "vk-smoke: SKIP" line is a FAILED job, not a pass (on the rig, a skip means the RADV device or the
#     embedded SPIR-V did not resolve);
#   * the printed "device (Vulkan):" line names a RADV gfx906 device, not llvmpipe (a lavapipe result on
#     the rig means VK_ICD_FILENAMES was forced and does not qualify);
#   * the rig_queue JSON line for the job has rc=0 and 0 UE / 0 DE on all six RAS blocks (a GPU page
#     fault during a compute dispatch shows up as a UE, not as a wrong number);
#   * a mismatch prints "<register>: <register> vs ir/cpu.cpp: element i actual=... expected=..." -- the
#     message names the operand, so attach it to the queue JSON verbatim.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
BUILD=${VJ309_BUILD:-$REPO/build-vk}
VEGAJET=$BUILD/vegajet
REGISTERS=${VJ309_REGISTERS:-"gemv_f32 gemv_q8_0 gemv_q4 rmsnorm swiglu softmax"}

if [[ ! -x $VEGAJET ]]; then
    echo "STOP: $VEGAJET is not built. Configure with -DVEGAJET_VULKAN=ON (see the header) first." >&2
    exit 2
fi

cd "$REPO"

# Job 0 -- what the registry reports on this host, before any card is taken. Read-only apart from the
# one-shot Vulkan probe (loader, the VJ_VK_DEVICE device, then destroyed); no model, no kernel.
# Pass: exit 0 and the "vulkan" line says [available] with a device name and "SPIR-V embedded".
(
    export VEGAJET_BIN=$VEGAJET
    tools/rig_queue.sh --cards 0 --timeout 120 --label vj309-features -- \
        env VJ_VK_DEVICE='RADV#0' "$VEGAJET" features
)

# Job 1 -- first RADV gfx906 device (Radeon VII on the reference box, first MI50 here): every register.
# Pass: exit 0 with "vk-smoke: ok: 6 Vulkan registers match ir/cpu.cpp and repeat bitwise" and a RADV
# device line (see the header).
(
    export VEGAJET_BIN=$VEGAJET
    tools/rig_queue.sh --cards 0 --label vj309-smoke-card0 -- \
        env VJ_VK_DEVICE='RADV#0' "$VEGAJET" vk-smoke
)

# Job 2 -- the same registers on the second RADV gfx906 device (MI50, same ISA). A failure on only one of
# the two cards is a driver/queue artefact, not a kernel error, and must be recorded as such.
# Pass: exit 0 with the same ok line and an MI50 device line.
(
    export VEGAJET_BIN=$VEGAJET
    tools/rig_queue.sh --cards 1 --label vj309-smoke-card1 -- \
        env VJ_VK_DEVICE='RADV#1' "$VEGAJET" vk-smoke
)

# Job 3 -- the bench path per register on card0: proves `bench --backend vulkan --op` reaches
# backends/vulkan exactly as vk-smoke does ("bench --backend vulkan: ok: <register> ...").
# Pass per register: rc=0 and that ok line; any other rc fails the run (set -e).
for op in $REGISTERS; do
    (
        export VEGAJET_BIN=$VEGAJET
        tools/rig_queue.sh --cards 0 --label "vj309-bench-$op" -- \
            env VJ_VK_DEVICE='RADV#0' "$VEGAJET" bench --backend vulkan --op "$op"
    )
done

# Job 4 -- capability record for the VJ-310 qualification file (device name, driver version, api
# version, push-constant and storage-buffer limits that the backend asserts at init).
# Pass: the command exits 0 and the captured summary names a RADV gfx906 device.
(
    export VEGAJET_BIN=$VEGAJET
    tools/rig_queue.sh --cards 0 --label vj309-caps -- \
        env VJ_VK_DEVICE='RADV#0' sh -c 'vulkaninfo --summary >&2'
)
