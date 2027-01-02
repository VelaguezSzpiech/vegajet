#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Reproduce every number in REPORT.md.  Offline only: hipcc compiles for gfx906 without running
# anything, the parity test is a host binary, and the audit parses the ELF.  Nothing here opens
# /dev/kfd, gpuq, rocm-smi or any live tree.
set -euo pipefail

WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROCM=/opt/rocm
LLVM=$ROCM-6.4.1/lib/llvm/bin
HOSTSRC=/srv/dev-bulk/builds/vj-ds41-1214/w11-w4a4-trunk-pack/src   # read-only reference tree

cd "$WORK"
mkdir -p build

echo "== 1/5 project ISA scanner (read-only sources, built into \$WORK/build)"
if [ ! -x build/vj_isa_scan ]; then
  g++ -O2 -std=c++17 -I"$HOSTSRC" -o build/vj_isa_scan \
      "$HOSTSRC/core/hsaco_isa_scan.cpp" "$HOSTSRC/tools/vj_isa_scan_main.cpp"
fi
echo "   ok"

echo "== 2/5 hipcc --offload-arch=gfx906 (compile only)"
$ROCM/bin/hipcc --offload-arch=gfx906 -O3 -std=c++17 -Wall -Wextra \
    -c vj_subwave_dot8_k768.hip -o build/vj_subwave_dot8_k768.o
echo "   ok"

echo "== 3/5 extract the gfx906 code object and audit it"
python3 audit/extract_hsaco.py build/vj_subwave_dot8_k768.o build/vj_subwave_dot8_k768.hsaco
python3 audit/audit_hsaco.py build/vj_subwave_dot8_k768.hsaco | tee build/audit.txt
echo
echo "   project scanner (independent of the python audit):"
./build/vj_isa_scan build/vj_subwave_dot8_k768.hsaco | sed 's/^/   /'

echo "== 3b/5 reference baseline (read-only tree, for the §6 load-shape A/B)"
if [ ! -f build/baseline/base.hsaco ]; then
  mkdir -p build/baseline
  $ROCM/bin/hipcc --offload-arch=gfx906 -O3 -std=c++17 \
      -c "$HOSTSRC/ops/kernels/vj_sub4_dot8_gemv.hip" -o build/baseline/base.o
  python3 audit/extract_hsaco.py build/baseline/base.o build/baseline/base.hsaco
fi
./build/vj_isa_scan build/baseline/base.hsaco | sed 's/^/   /'

echo "== 4/5 CPU parity test (same header the kernels instantiate)"
g++ -std=c++17 -O2 -Wall -Wextra -o build/test_subwave_cpu test_subwave_cpu.cpp
./build/test_subwave_cpu | tee build/parity.txt

echo "== 5/5 result"
grep -q '"pass": true' build/audit.txt && echo "   HSACO audit: PASS" || { echo "   HSACO audit: FAIL"; exit 1; }
grep -q '^PASS (0 failures)' build/parity.txt && echo "   CPU parity: PASS" || { echo "   CPU parity: FAIL"; exit 1; }
echo "   all gates green"
