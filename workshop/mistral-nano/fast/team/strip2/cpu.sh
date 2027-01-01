#!/bin/bash
set -euo pipefail
source env.sh
# Remove only the HIP include, address-space qualifier and kernel entry wrappers.
awk '/^#include/{next} /^extern "C"/{exit} {gsub(/__attribute__\(\(address_space\(4\)\)\)/,"");print}' ops/kernels/m5n/vj_m5n_roll_strip.hip > tmp/roll_body.inc
build g++ -std=c++20 -O2 -g0 -fno-strict-aliasing -ffp-contract=off -march=native -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie "${flags[@]}" cpu.cpp -o obj/cpu
obj/cpu "$B/../release/work"
