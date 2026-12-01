#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
# Prerequisite: MANUAL_RUN J0 configured the qualified GPU build.
# Build/ELF inspection is CPU-only: no KFD/render-node access, no queue required.
cmake --build build/gpu-gfx906 --target vegajet_kfd vj_kfd_devices -j2
bash tools/abi_check.sh build/gpu-gfx906/libvegajet-kfd.so.1
# Pass: C consumer links only libvegajet-kfd, prints KFD devices: 1 and
# PASS standalone KFD C consumer; queued ECC deltas remain zero.
tools/rig_queue.sh --cards 0 --label VJ-403-devices -- env VJ_GPU_DEVICES=0 build/gpu-gfx906/vj_kfd_devices --expect 1
# Runtime parity/performance qualification remains MANUAL_RUN J2: no new claim
# of unchanged GPU behavior, hardware support or sdk-v1 tagging without that gate.
