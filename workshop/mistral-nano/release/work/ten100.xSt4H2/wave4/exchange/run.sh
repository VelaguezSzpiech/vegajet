#!/usr/bin/env bash
# CPU test, then the gfx906 code object. No GPU access. CXX needs _Float16 in C++ (g++ 13+ or clang++ 15+).
set -eu
cd "$(dirname "$0")"
export TMPDIR="$PWD"
"${CXX:-g++}" -std=c++20 -O2 -Wall -Wextra -pthread test_star.cpp -o test_star
./test_star
/srv/dev/opt/therock-7.12/bin/hipcc --genco --offload-arch=gfx906 -O3 -std=c++20 \
    -I"$PWD" -I"$PWD/../../code" -I"$PWD/../../../../src" ar_mix_star.hip -o vj_m5n_ar_mix_star.hsaco
sha256sum vj_m5n_ar_mix_star.hsaco
echo "Next: vj_strict_gate.py --max-vgpr 48 with the MixFastKA kernarg map (see ../../spcheck)"
