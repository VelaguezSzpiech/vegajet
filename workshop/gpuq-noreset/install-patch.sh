#!/bin/bash
# Owner decision needed. Loads the reset block now and at every start; DKMS rebuilds it for new kernels.
# Undo: echo 0 > /sys/kernel/livepatch/gpuq_noreset/enabled; rm /etc/modules-load.d/gpuq-noreset.conf; dkms remove gpuq-noreset/1.0 --all
set -e; cd "$(dirname "$0")"; [ "$(id -u)" = 0 ]
install -d /usr/src/gpuq-noreset-1.0; install -m 644 gpuq_noreset.c Makefile dkms.conf /usr/src/gpuq-noreset-1.0/
dkms install gpuq-noreset/1.0; modprobe gpuq_noreset; echo gpuq_noreset > /etc/modules-load.d/gpuq-noreset.conf
for i in $(seq 30); do [ "$(cat /sys/kernel/livepatch/gpuq_noreset/transition)" = 0 ] && break; sleep 1; done
grep -H . /sys/kernel/livepatch/gpuq_noreset/{enabled,transition} /sys/kernel/livepatch/gpuq_noreset/amdgpu/patched
