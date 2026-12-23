#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU-only, bit-exact parity of ops/kernels/vj_prefill_turbo.hip against the verbatim kernels it replaces
# (vj_vm_gemm.hip::vj_vm_gemm_q4_kernel, vj_ds41_csa.hip::vj_ds41_idx_score). No HIP runtime, no device.
#   VJ_REPO  tree holding the ORIGINAL kernels (default: this checkout)
#   OUT      scratch dir (default: <repo>/build-cpu/w76_prefill_turbo, ignored by .gitignore)
set -euo pipefail
T=$(cd "$(dirname "$0")" && pwd)
R=${VJ_REPO:-$T/..}
OUT=${OUT:-$T/../build-cpu/w76_prefill_turbo}
mkdir -p "$OUT/hip"
touch "$OUT/hip/hip_runtime.h" "$OUT/hip/hip_fp16.h"
awk '/^void vj_vm_gemm_q4_kernel\(/{f=1} f{print} f&&/^}/{exit}' "$R/ops/kernels/vj_vm_gemm.hip" >"$OUT/w76_orig_q4.inc"
awk '/^VJ_IDX_BODY vj_ds41_idx_score\(/{f=1} f{print} f&&/^}/{exit}' "$R/ops/kernels/vj_ds41_csa.hip" \
    >"$OUT/w76_orig_idx_score.inc"
test -s "$OUT/w76_orig_q4.inc" && test -s "$OUT/w76_orig_idx_score.inc"
CXX=${CXX:-g++}
# Originals: -mfma -ffp-contract=fast + avoid-fma-max-bits=0 reproduce gfx906 v_fmac_f32 contraction of `a += b * c`.
$CXX -std=c++20 -O2 -mfma -ffp-contract=fast --param avoid-fma-max-bits=0 -Wno-attributes -I"$OUT" -I"$T" \
    -c "$T/w76_orig_kernels.cpp" -o "$OUT/w76_orig.o"
# Turbo kernels: every rounding step is explicit in the source, so contraction is off.
$CXX -std=c++20 -O2 -mfma -ffp-contract=off -Wno-attributes -I"$OUT" -I"$T" \
    -c "$T/test_w76_prefill_turbo_cpu.cpp" -o "$OUT/w76_test.o"
$CXX "$OUT/w76_orig.o" "$OUT/w76_test.o" -o "$OUT/test_w76_prefill_turbo_cpu"
exec "$OUT/test_w76_prefill_turbo_cpu"
