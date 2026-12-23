// SPDX-License-Identifier: AGPL-3.0-only
// The fp32 and Split-K 32x32 prefill products (--step-opts pre-gemm) and the bf16 router product (pre-router-gemm) of
// vj_m5n_gemm_q8.hip with 16-byte LDS reads.
#define M5N_GEMM_WIDE 1
#include "ops/kernels/m5n/vj_m5n_gemm_q8.hip"
