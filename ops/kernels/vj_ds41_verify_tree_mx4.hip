// SPDX-License-Identifier: AGPL-3.0-only
// Reuse both linear bodies: only publication and key lookup are path dependent.
#define VJ_IKEY_TREE 1
#include "vj_ds41_ikey_mx4.hip"
#include "vj_ds41_verify_tree.hpp"

extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_ikey_mx4_write_tree_m(vjidx::TreeIdxArgs p) {
    const auto& a = p.rows;
    const uint32_t m = blockIdx.y, d = vjds41tree::depth(p.anc, m), pos = a.pos0 + d;
    if (!a.ratio || (pos + 1u) % a.ratio) return;
    const uint64_t dst = d ? p.tree + uint64_t(m) * p.tree_stride : a.row(1, pos / a.ratio);
    ikey_mx4_write_body(mx4_gptr<float>(a.row(0, m)), mx4_gptr<uint8_t>(dst), 1u, 128u, 2u, vjds41tree::kMx4RowBytes,
                        blockIdx.x * blockDim.x + threadIdx.x);
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_idx_score_mx4_tree_m(vjidx::TreeIdxArgs p) {
    const auto& a = p.rows;
    const uint32_t m = blockIdx.y, t = blockIdx.x;
    const uint32_t n = (a.pos0 + vjds41tree::depth(p.anc, m) + 1u) / a.ratio;
    if (t >= n) return;
    const uint64_t key = vjds41tree::mx4_key(p, m, t);
    // key already addresses row t (live pitch 68, scratch pitch 80); output still uses blockIdx.x.
    idx_score_mx4_body(mx4_gptr<float>(a.row(0, m)), mx4_gptr<uint32_t>(key), mx4_gptr<float>(a.row(2, m)),
                       mx4_gptr<float>(a.row(3, m)), n, a.param[1], a.param[2], 0u);
    __builtin_amdgcn_s_waitcnt(0);
}
