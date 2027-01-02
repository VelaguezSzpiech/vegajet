#!/bin/bash
# emu.sh PROBE [ENV=..]: the probe of a kernel (window sparse index out) on the CPU emulator, unchanged sources, no card   (through ../../light.sh)
set -eu; O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O; cd /srv/dev/projects/hy41-flash/attn/src; p=$1; shift
clang++ -std=c++20 -O2 -g1 -march=native -ffp-contract=off -fno-stack-protector -DHY41_EMU -DPROBE="\"tools/hy41_${p}_probe.cpp\"" -Itests/hy41_hip_emu -I. -o $O/emu_$p tests/test_hy41_attn_emu.cpp -pthread -Wno-everything
[ -n "${BUILD_ONLY:-}" ] || env "$@" $O/emu_$p kernels
