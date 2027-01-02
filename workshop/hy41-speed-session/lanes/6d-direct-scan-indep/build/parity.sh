#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
flock /srv/dev-bulk/vj-ds41-swarm/locks/compile_1.lock nice -n 15 clang++ -std=c++20 -O2 -march=native -ffp-contract=off -pthread -DHY41_EMU -Isource/tests/hy41_hip_emu -Isource -Isource/include build/parity.cpp -o build/parity
nice -n 10 build/parity "$@" | tee build/parity.log
