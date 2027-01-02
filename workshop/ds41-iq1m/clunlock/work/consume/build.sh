#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
compile() {
  local name=$1 source=$2; shift 2
  nice -n15 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I../src -I../src/include "$@" "$source" -o consume/$name.b
  /opt/rocm/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=consume/$name.b --output=consume/$name.hsaco --unbundle
}
compile down consume/down.hip -DVJ_LUT_AHEAD=0 -DVJ_LUT_STEP=1 -DVJ_LUT_GU_T=1024 -DVJ_LUT_DN_T=1024 -DVJ_LUT_GU_VGPR=32 -DVJ_LUT_DN_VGPR=32
compile q1 ../src/ops/kernels/vj_ds41_iq1m_lut_q1_0.hip -DVJ_Q1_LUT_T=1024 -DVJ_Q1_LUT_PASS=36 -DVJ_Q1_LUT_VGPR=32
nice -n15 g++ -O2 -std=c++20 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -I../src -I../src/include consume/eng.cpp step/pl2/obj/{ds41_iq1m_loader,gguf_reader,quant_repacker}.cpp.o -L/opt/rocm/lib -lamdhip64 -o consume/eng
nice -n15 g++ -O2 -std=c++20 -include algorithm -I../src -I../src/include consume/check.cpp -o consume/check
nice -n15 consume/check lut/experts_l7.bin
python3 consume/gate.py
(cd consume; for f in *.hsaco; do printf '%s %s %s\n' "$(sha256sum "$f" | cut -d' ' -f1)" "$(stat -c%s "$f")" "$f"; done >SHA256SUMS)
