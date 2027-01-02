#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
nice -n15 hipcc --genco --offload-arch=gfx906 -O3 -std=c++17 -I../src -DVJ_LUT_AHEAD=1 -DVJ_LUT_STEP=1 -DVJ_LUT_GU_T=1024 -DVJ_LUT_DN_T=512 -DVJ_LUT_GU_VGPR=48 -DVJ_LUT_DN_VGPR=48 row/row.hip -o row/row.b
/opt/rocm/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=row/row.b --output=row/row.hsaco --unbundle
nice -n15 g++ -O2 -std=c++20 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -I../src -I../src/include row/eng.cpp step/pl2/obj/{ds41_iq1m_loader,gguf_reader,quant_repacker}.cpp.o -L/opt/rocm/lib -lamdhip64 -o row/eng
python3 row/gate.py
(cd row; for f in *.hsaco; do printf '%s %s %s\n' "$(sha256sum "$f" | cut -d' ' -f1)" "$(stat -c%s "$f")" "$f"; done >SHA256SUMS)
