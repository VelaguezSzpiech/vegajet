#!/usr/bin/env bash
# Offline build for the 32K DSpark draft-head shortlist (no GPU, no ROCm runtime, no /dev/kfd).
#   ./build.sh          hipcc gfx906 compile-only + resource/instruction audit
#   ./build.sh emu      ... and build + run the CPU parity test against the real kernel source
#   ./build.sh all      ... and rebuild dspark_shortlist_32k.bin + the savings model
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"; cd "$W"
mkdir -p build
HIPCC=/opt/rocm/bin/hipcc
# vj_dspark_common.h is w6's shared primitive header (pack_tropical / tropical_max / uniform_open01): the BAR0 word
# encoding must have ONE definition, so this file includes it instead of copying it.
INC="-I$W -I$W/../w6-dspark-m6"

echo "== hipcc --offload-arch=gfx906 -O3 (compile only) =="
$HIPCC --offload-arch=gfx906 -O3 $INC --genco --no-gpu-bundle-output \
    -Rpass-analysis=kernel-resource-usage -o build/vj_dspark_shortlist_argmax.hsaco \
    vj_dspark_shortlist_argmax.hip 2> build/vj_dspark_shortlist_argmax.remarks.txt
if grep -qE "error|warning:" build/vj_dspark_shortlist_argmax.remarks.txt; then
  echo "compiler diagnostics:"; grep -E "error|warning:" build/vj_dspark_shortlist_argmax.remarks.txt; exit 1
fi
echo "   OK  build/vj_dspark_shortlist_argmax.hsaco"

echo "== static audit (gates: .text<=24576, VGPR<=64, 0 scratch/spills, lds_dword=0, s_bfe_i64=0, wbinvl1=0) =="
python3 audit_hsaco.py "$W"

if [[ "${1:-}" == "emu" || "${1:-}" == "all" ]]; then
  echo "== CPU parity test (real kernel source executed through emu/hip/hip_runtime.h) =="
  g++ -std=c++17 -O2 -pthread -DVJ_HIP_EMU -I"$W/emu" $INC -o build/parity_test test_shortlist_parity.cpp
  ./build/parity_test | tee build/parity.log
fi

if [[ "${1:-}" == "all" ]]; then
  echo "== shortlist build + coverage (real tokenizer; python3 lacks \`tokenizers\`, so use the hf venv) =="
  PY=$HOME/venvs/hfconvert/bin/python
  [[ -x $PY ]] || PY=python3
  $PY build_dspark_shortlist.py | tee build/shortlist_build.log
  $PY sim_shortlist_savings.py | tee build/savings.log
fi
