#!/bin/bash
# Build & verify the wave-level Q8 product trace kernel and host probe (CPU only; does NOT touch engine_v7/mod/).
set -euo pipefail
R=/srv/dev/projects/hy41-flash
W=$R/prefill/work
S=$R/prefill/src
O=/srv/dev-bulk/builds/hy41/prefill/gemm_trace
mkdir -p "$O"
rm -f "$O/SHA256SUMS.trace" "$O/hy41_prefill_gemm_trace" "$O/vj_hy41_prefill_gemm_trace.hsaco"

# Copy the frozen audited base gemm.hsaco from engine_v7/mod so base arm is bit-identical to engine_v7
cp /srv/dev-bulk/builds/hy41/prefill/engine_v7/mod/vj_hy41_prefill_gemm.hsaco "$O/vj_hy41_prefill_gemm.hsaco"

# Build vj_hy41_prefill_gemm_trace.hsaco (exact same compiler flags as build.sh)
S="$S" O="$O" "$W/build.sh" ops/kernels/vj_hy41_prefill_gemm_trace.hip

# Strict ISA gate (0 flat, 0 scratch, 0 VGPR/SGPR spills, <= 64 VGPR, < 24576 B) + mode 0xf0 check
python3 -B "$S/tools/vj_strict_gate.py" --max-vgpr 64 "$O/vj_hy41_prefill_gemm_trace.hsaco"
python3 -B -c "
import sys; sys.path.insert(0, '$S/tools')
from pathlib import Path; import hy41_prefill_objects as o
ok = o.inspect(Path('$O/vj_hy41_prefill_gemm_trace.hsaco'), '/opt/rocm-6.4.1/lib/llvm/bin/llvm-readelf')
sys.exit(0 if ok else 1)
"

# Build host probe (HIP)
"$R/light.sh" timeout 55 g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter \
  -D__HIP_PLATFORM_AMD__ -I"$S" -I/opt/rocm-6.4.1/include \
  "$S/tools/hy41_prefill_gemm_trace.cpp" -o "$O/hy41_prefill_gemm_trace" \
  -L/opt/rocm-6.4.1/lib -lamdhip64 -Wl,-rpath,/opt/rocm-6.4.1/lib

# CPU dry bounds check across all 4 cases x {96, 128} rows x {128, 256, 512, 1024} chunks
"$O/hy41_prefill_gemm_trace" "$O" --dry --rows 96 128

(cd "$O" && sha256sum hy41_prefill_gemm_trace vj_hy41_prefill_gemm.hsaco vj_hy41_prefill_gemm_trace.hsaco > SHA256SUMS.trace)
echo "BUILT gemm_trace cleanly: $O"
