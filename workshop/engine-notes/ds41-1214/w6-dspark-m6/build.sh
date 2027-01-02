#!/usr/bin/env bash
# Offline build: hipcc gfx906 compile-only (no GPU), resource audit, optional CPU emulation test.
#   ./build.sh            -> HSACOs + AUDIT.md/audit.json
#   ./build.sh emu        -> also builds + runs build/emu_kernels_test (kernel source executed on CPU)
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"; cd "$W"; mkdir -p build
HIPCC=/opt/rocm/bin/hipcc
for f in vj_dspark_markov_draft vj_verify_tropical_argmax_tp3; do
  $HIPCC --offload-arch=gfx906 -O3 -I"$W" --genco --no-gpu-bundle-output -Rpass-analysis=kernel-resource-usage \
      -o build/$f.hsaco $f.hip 2> build/$f.remarks.txt || { cat build/$f.remarks.txt; exit 1; }
  grep -E "error|warning:" build/$f.remarks.txt && { echo "diagnostics above"; exit 1; } || true
done
$HOME/venvs/hfconvert/bin/python -I audit_hsaco.py "$W"
if [[ "${1:-}" == "emu" ]]; then
  $HOME/venvs/hfconvert/bin/python -I gen_fixtures.py "$W"
  g++ -std=c++17 -O2 -pthread -DVJ_HIP_EMU -I"$W/emu" -I"$W" -o build/emu_kernels_test emu/test_kernels_emu.cpp
  ./build/emu_kernels_test | tee build/emu_run.log
fi
