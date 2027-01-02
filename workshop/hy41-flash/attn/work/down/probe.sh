#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/attn/src; O=/srv/dev-bulk/builds/hy41/attn; G=/srv/dev-bulk/builds/hy41/attn/cmake/generated; export TMPDIR=$O
g++ -std=c++20 -O2 -Wall -Wextra -Wno-missing-field-initializers -ffp-contract=off -I. -I$G -Iinclude -I/usr/include/libdrm tools/hy41_down_probe.cpp $O/obj/{kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $O/down/bin/hy41_down_probe
