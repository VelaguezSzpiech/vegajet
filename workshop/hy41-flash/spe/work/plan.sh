#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/spe/src
export B=/srv/dev-bulk/builds/hy41/s1227b/spe/v3
export TMPDIR=$B/tmp
clang++ -O0 -g0 -std=c++20 -ffunction-sections -fdata-sections -Wl,--gc-sections -I. -Iinclude -I/usr/include/libdrm tests/test_hy41_split16_plan.cpp -o $B/plan -Wno-everything -pthread
$B/plan
