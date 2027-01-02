#!/usr/bin/env bash
# Reproduce every number in REPORT.md.
# OFFLINE ONLY: TheRock 7.12 compile for gfx906 + CPU parity. No GPU, no /dev/kfd, no gpuq, no rocm-smi,
# and nothing outside this directory is written.
#
#   ./run_all.sh          compile + audit + parity
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"; cd "$W"
TC=/srv/dev/opt/therock-7.12
CC=$TC/bin/amdclang++
mkdir -p build hsaco

echo "== 1/5 TheRock 7.12 gfx906 device compile (compile only, no --genco in 7.12) =="
$CC --version | head -1
for o in vj_moe_dot8_swl10_k7 vj_ds41_lmhead_w4_tropical; do
  $CC -x hip --offload-arch=gfx906 -O3 -I"$W" --cuda-device-only -c \
      -Rpass-analysis=kernel-resource-usage -o "build/$o.bundle.o" "$o.hip" \
      2> "build/$o.remarks.txt"
  if grep -qE "error:" "build/$o.remarks.txt"; then
    echo "compile FAILED:"; grep -E "error:" "build/$o.remarks.txt"; exit 1
  fi
  python3 extract_hsaco.py "build/$o.bundle.o" "hsaco/$o.hsaco"
done

echo "== 2/5 static gate audit =="
python3 audit_hsaco.py "$W"

echo "== 3/5 CPU parity: unified k=7 MoE =="
g++ -std=c++17 -O2 -march=native -o build/test_moe_k7 test_moe_k7_parity.cpp
./build/test_moe_k7 | tee build/parity_moe.log

echo "== 4/5 CPU parity: straight-line W4 LM head + TP=3 tropical argmax =="
g++ -std=c++17 -O2 -march=native -o build/test_lmhead test_lmhead_parity.cpp
./build/test_lmhead | tee build/parity_lmhead.log

echo "== 5/5 done =="
