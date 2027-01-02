// SPDX-License-Identifier: AGPL-3.0-only
// Attention input and attention core of k = 2..4 rows with ONE read of the shared weights: vj_hy41_rm.hip, but q_a | kv_a (| index_k) and attn_gate are products of a
// tile with the activations of all k rows (rows64k, the sums of the one-row kernel in the same order), done by the groups of row 0; those of the other rows return.
// Arguments, grid and results as vj_hy41_rm_in4 and vj_hy41_rm_core. Only for rows whose activations lie kDim floats apart (rmk_fits).
#define VJ_RM_NO_ENTRY
#include "ops/kernels/hy41/vj_hy41_rm.hip"
#include "ops/kernels/hy41/vj_hy41_rows_q8s.hiph"
namespace {
template <uint32_t K> __device__ __forceinline__ void rmk_product(uint64_t w, uint64_t x, uint32_t t, uint32_t lane, uint32_t wave, float* part) {   // part[row][wave][lane]
    const uint32_t first = wave * 12u;
    float v[K];
    rows64k<K, kDim, false>(w + (uint64_t(t) * 48u + first) * kQ8sRec, x + uint64_t(first * 64u) * 4u, 12u, v);
    UN for (uint32_t r = 0; r < K; ++r) part[(r * 4u + wave) * 64u + lane] = v[r];
    __syncthreads();
}
template <uint32_t K> __device__ __forceinline__ void rmk_in(const RmInKA& k, float* part) {
    const Q8sInKA& a = k.a.in;
    if (rm_who() != 0u) return;
    const uint32_t g = q8s::uniform(rm_group().x);
    const uint32_t seg = (g >= a.wg_end[0] ? 1u : 0u) + (g >= a.wg_end[1] ? 1u : 0u) + (g >= a.wg_end[2] ? 1u : 0u);
    if (seg >= a.nseg || g >= a.wg_end[seg]) return;
    const uint32_t t = g - (seg == 0u ? 0u : a.wg_end[seg - 1u]), lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
    rmk_product<K>(a.w[seg], a.x, t, lane, wave, part);
    if (wave >= K) return;                                                   // wave r adds the parts of row r
    const uint32_t at = wave * 256u + lane;
    float s = part[at];
    UN for (uint32_t j = 1u; j < 4u; ++j) s += part[at + j * 64u];
    gp<float>(a.y[seg] + uint64_t(k.y[seg]) * wave * 64u)[t * 64u + lane] = s;
    if (seg != 0u) return;
    const uint64_t qd = k.a.qd + uint64_t(k.qd) * wave * 64u;
    gp<float>(qd)[t * 64u + lane] = s * gp<const float>(k.a.d)[t * 64u + lane];
    const float ss = wsum(s * s);
    if (lane == 0u) gp<float>(qd)[kQRank + t] = ss;
}
template <uint32_t K> __device__ __forceinline__ void rmk_core(const RmCoreKA& rm_k, Four* lds) {
    const uint32_t who = rm_who(), g = q8s::uniform(rm_group().x);
    if (g >= rm_k.unused && who == 0u) {                                     // unused: first gate group of row 0 (rmk_gate_from); no other argument of the core is needed here
        const uint32_t t = g - rm_k.unused, lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
        if (t >= rm_k.a.gate_tiles) return;
        float* part = reinterpret_cast<float*>(lds);
        rmk_product<K>(rm_k.a.gate_w, rm_k.a.x, t, lane, wave, part);
        if (wave >= K) return;
        const uint32_t at = wave * 256u + lane;
        gp<float>(rm_k.a.gate_y + uint64_t(rm_k.gate_y) * wave * 64u)[t * 64u + lane] = part[at] + part[at + 64u] + part[at + 128u] + part[at + 192u];
        return;
    }
    BesideKA a = rm_k.a;
    rm_plan(a, a.pos + who);
    if (g < a.core) { rm_role(a, rm_k, who, 0u); core_role(a, g, lds); }
    else if (g < a.core + a.store) { rm_role(a, rm_k, who, 1u); store_role(a, reinterpret_cast<float*>(lds), RmClose{uint64_t(rm_k.pool_rope) * 64u, rm_k.closed, who, a.pad}); }
}
static_assert(sizeof(Four) * 4u * kKvRow >= 4096u);
}  // namespace
#define RMK(K) \
    RM_K(vj_hy41_rmk_in4_k##K, 256, 64, RmInKA) { RM_ARGS(RmInKA, args); __shared__ float part[K * 256]; rmk_in<K>(rm_k, part); } \
    RM_K(vj_hy41_rmk_core_k##K, 256, 64, RmCoreKA) { RM_ARGS(RmCoreKA, args); __shared__ Four lds[4u * kKvRow]; rmk_core<K>(rm_k, lds); }
RMK(2)
RMK(3)
RMK(4)
