// SPDX-License-Identifier: AGPL-3.0-only
// Products of the draft step with Q8_0 weights in the q8s layout. The kernel body is lane ffn's rows_q8s; only the row count and the distance
// between two activation vectors are the draft's: 3072 (norm outputs, FFN share), 1024 (q_a) or the value columns of the card (o_proj).
// q8w8: 512 threads, one tile of 64 matrix rows per group, 8 waves. q8w16: 1024 threads for matrices of 6144 columns and one activation vector.
#include "ops/kernels/hy41/vj_hy41_rows_q8s.hiph"
#define DQ8(name, threads, K, W, STEP) \
    extern "C" __global__ __launch_bounds__(threads, 1) __attribute__((amdgpu_num_vgpr(64))) void name(RowsQ8sKA a) { rows_q8s<K, W, STEP>(a); }
DQ8(vj_hy41_draft_q8w8_1, 512, 1u, 8u, 3072u)
DQ8(vj_hy41_draft_q8w16_1, 1024, 1u, 16u, 3072u)
DQ8(vj_hy41_draft_q8w8_3v3072, 512, 3u, 8u, 3072u)
DQ8(vj_hy41_draft_q8w8_3v2816, 512, 3u, 8u, 2816u)
DQ8(vj_hy41_draft_q8w8_3v2560, 512, 3u, 8u, 2560u)
DQ8(vj_hy41_draft_q8w8_3v1024, 512, 3u, 8u, 1024u)
