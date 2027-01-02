#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/spf/src
O=/srv/dev-bulk/builds/hy41/s1227b/spf; S=/srv/dev/projects/irongate/sim
export TMPDIR=$O/tmp PYTHONDONTWRITEBYTECODE=1
if [ "$1" = build ]; then
  flags=(); if grep -q 'struct ScreenRowsKA' core/hy41_attn_layout.hpp; then flags+=(-DHAVE_SCREEN_ROWS); fi
  ../../heavy.sh clang++ "${flags[@]}" -O2 -std=c++20 -ffp-contract=off -I. -D__HIP_PLATFORM_AMD__ -I/opt/rocm-6.4.1/include ../work/sim.cpp $S/fakekfd.so -o $O/sim -Wno-everything
  exit
fi
export SIM_WORKERS=4 SUMMARY=$O/${BUILD:-k}/sim-$1-$2-$3.json
../../sim.sh timeout 720 $S/forecast $O/sim $O/${BUILD:-k}/vj_hy41_stripe_index.hsaco "$@"
