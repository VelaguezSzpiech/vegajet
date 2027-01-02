#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/spf/src
O=/srv/dev-bulk/builds/hy41/s1227b/spf
export TMPDIR=$O/tmp
ulimit -c 0
p=${1:-direct}
../../heavy.sh clang++ -std=c++20 -O2 -g1 -march=native -ffp-contract=off -fno-stack-protector -DHY41_EMU -Itests/hy41_hip_emu -I. -Iinclude -o $O/$p tests/test_hy41_$p.cpp -pthread -Wno-everything
shift || :
timeout 100 $O/$p "$@"
