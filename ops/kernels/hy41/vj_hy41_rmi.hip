// SPDX-License-Identifier: AGPL-3.0-only
// Attention input (q_a | kv_a (| index_k)) and attention values for k = 1..4 rows with one read of the weights for two rows, spread over enough waves (pattern: `out`,
// vj_hy41_rows_q8s16_k). The one-row kernels add up four partial sums, each a chain over 12 (values: 2) records, v = fma(d, scale, v). Only that chain has an
// order; the products d of a record of 32 columns do not depend on it. So a partial sum is shared by STAGES waves: every wave computes the products of its own
// records first, then the waves pass the chain on, one stage after the other, inside the group (a barrier a stage, no wait for another group).
// Arguments as vj_hy41_rm_in4 and vj_hy41_rm_val; grid: groups of the one-row launch x pairs of rows. Compile with -mllvm
// -structurizecfg-skip-uniform-regions and with -ffp-contract=off.
#define VJ_RM_NO_ENTRY
#include "ops/kernels/hy41/vj_hy41_rm.hip"
#include "ops/kernels/hy41/vj_hy41_rows_q8s.hiph"
namespace {
constexpr uint32_t kParts = 4u;
// d[h][r]: products of half h (32 columns) of the R records with row r. DEEP records in flight.
template <uint32_t K, uint32_t STEP, uint32_t R, uint32_t DEEP> __device__ __forceinline__ void halves(uint64_t w, uint64_t x, float (&d)[2u * R][K], uint32_t (&s)[R]) {
    constexpr uint32_t C = K <= 2u ? 16u : 8u, N = 64u / C;
    const auto xp = q8s::cp(x);
    Two<K, C> xs;
    xs.b[0] = ask<K, C, STEP>(xp);
    __builtin_amdgcn_sched_barrier(0);
    q8s::Rec q[DEEP];
    UN for (uint32_t i = 0; i < DEEP; ++i) q[i] = q8s::load_rec(w + i * kQ8sRec);
    __builtin_amdgcn_sched_barrier(0);
    UN for (uint32_t i = 0; i < R; ++i) {
        auto& rec = q[i % DEEP];
        UN for (uint32_t c = 0; c < N; ++c) {
            const uint32_t col = c * C, p = col / 16u, h = 2u * i + col / 32u;
            auto& cur = xs.b[c & 1u];
            settle(cur.r);
            const Buf<K, C> use = cur;
            const bool more = c + 1u < N || i + 1u < R;
            xs.b[(c & 1u) ^ 1u] = ask<K, C, STEP>(more ? xp + i * 64u + col + C : xp);      // after the last record: a repeat, a hit in the scalar cache
            __builtin_amdgcn_sched_barrier(0);
            if (col % 32u == 0u) UN for (uint32_t r = 0; r < K; ++r) d[h][r] = 0.f;
            UN for (uint32_t j = 0; j < C; j += 4u) {
                const uint32_t v[4] = {rec.q[p].x, rec.q[p].y, rec.q[p].z, rec.q[p].w};
                float a[K][4];
                UN for (uint32_t r = 0; r < K; ++r) UN for (uint32_t m = 0; m < 4u; ++m) a[r][m] = use.r[r][j + m];
                dot4k<true, K>(v[(col + j) % 16u / 4u], a, d[h]);
            }
            if (c + 1u == N) s[i] = rec.s;
            __builtin_amdgcn_sched_barrier(0);
            const uint32_t end = col + C;
            if (i + DEEP < R) {
                const uint64_t nw = w + (i + DEEP) * kQ8sRec;
                if (end % 16u == 0u) q8s::refill(rec, nw, end / 16u - 1u);
                if (end == 64u) q8s::refill(rec, nw, 4u);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}
// The group's tile: part[row][partial sum][lane] holds the finished partial sums afterwards.
template <uint32_t K, uint32_t STEP, uint32_t STAGES, uint32_t R, uint32_t DEEP> __device__ __forceinline__ void chained(uint64_t w, uint64_t x, uint32_t lane, uint32_t wave, float* part) {
    const uint32_t p = q8s::uniform(wave / STAGES), stage = q8s::uniform(wave % STAGES), first = wave * R;
    float d[2u * R][K];
    uint32_t s[R];
    halves<K, STEP, R, DEEP>(w + first * kQ8sRec, x + uint64_t(first * 64u) * 4u, d, s);
    UN for (uint32_t t = 0; t < STAGES; ++t) {
        if (t == stage) UN for (uint32_t r = 0; r < K; ++r) {
            float* at = part + (r * kParts + p) * 64u + lane;
            float v = t ? *at : 0.f;
            UN for (uint32_t h = 0; h < 2u * R; ++h) v = fmaf(d[h][r], half_of(s[h / 2u], h & 1u), v);
            *at = v;
        }
        __syncthreads();
    }
}
__device__ __forceinline__ float total(const float* part, uint32_t r, uint32_t lane) {
    const float* q = part + r * kParts * 64u + lane;
    return q[0] + q[64] + q[128] + q[192];
}
__device__ __forceinline__ float lane_f(uint64_t base) { float v; __builtin_memcpy(&v, gp<const uint8_t>(base) + ((threadIdx.x & 63u) << 2), 4); return v; }
template <uint32_t K, uint32_t W> __device__ __forceinline__ void rmi_in(const RmInKA& k, float* part, uint32_t from = 0u) {
    const Q8sInKA& a = k.a.in;
    const uint32_t g = q8s::uniform(blockIdx.x), lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6), e0 = a.wg_end[0], e1 = a.wg_end[1], e2 = a.wg_end[2];
    const bool s1 = g >= e0, s2 = g >= e1;
    const uint32_t seg = (s1 ? 1u : 0u) + (s2 ? 1u : 0u);
    if (q8s::first_lane(uint32_t(g >= e2) | uint32_t(seg >= a.nseg) | uint32_t(a.nseg > 3u))) return;
    const auto of = [&](auto x, auto y, auto z) { return s2 ? z : s1 ? y : x; };
    const uint64_t w = of(a.w[0], a.w[1], a.w[2]), y = of(a.y[0], a.y[1], a.y[2]), ys = of(k.y[0], k.y[1], k.y[2]);
    const uint32_t t = g - of(0u, e0, e1);
    const float f = lane_f(s1 ? a.x : k.a.d + uint64_t(t) * 256u);      // other segments: a repeat, unused
    __builtin_amdgcn_sched_barrier(0);
    chained<K, kDim, W / kParts, 48u / W, (K <= 2u && 48u / W > 1u ? 2u : 1u)>(w + uint64_t(t) * 48u * kQ8sRec, a.x, lane, wave, part);
    if (wave - from >= K - from) return;                                     // wave r finishes row r, from the first one that is wanted
    const float s = total(part, wave, lane);
    gp<float>(y + ys * wave * 64u)[t * 64u + lane] = s;
    if (s1) return;
    const uint64_t qd = k.a.qd + uint64_t(k.qd) * wave * 64u;
    gp<float>(qd)[t * 64u + lane] = s * f;
    const float ss = wsum(s * s);
    if (lane == 0u) gp<float>(qd)[kQRank + t] = ss;
}
template <uint32_t K, uint32_t W> __device__ __forceinline__ void rmi_val(const RmValKA& k, float* part, uint32_t from = 0u) {
    const ValuesKA& a = k.a;
    const uint32_t g = q8s::uniform(blockIdx.x), h = g >> 2, lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
    if (h >= a.nh) return;
    const uint32_t row = wave < K ? wave : 0u;
    const float gate = lane_f(a.gate + uint64_t(k.gate) * row * 64u + uint64_t(g) * 256u);
    __builtin_amdgcn_sched_barrier(0);
    chained<K, kRmLatRow, W / kParts, 8u / W, 8u / W>(a.v_b + uint64_t(g) * 8u * kQ8sRec, a.lat + uint64_t(h) * 2048u, lane, wave, part);
    if (wave - from >= K - from) return;
    gp<float>(a.o + uint64_t(k.o) * wave * 64u)[g * 64u + lane] = total(part, wave, lane) * (1.0f / (1.0f + simd::expf1(-gate)));
}
// Rows 2 * y and 2 * y + 1 (of three rows the second group takes rows 1 and 2 and stores row 2 only): sixteen columns a scalar load instead of eight, the weights are read twice at most.
__device__ __forceinline__ void shift(uint64_t& p, uint32_t step, uint32_t r) { p += uint64_t(step) * r * 64u; }
template <uint32_t K> __device__ __forceinline__ void rmi_in_pairs(const RmInKA& args) {
    __shared__ float part[2u * kParts * 64u];
    RmInKA k = args;
    const uint32_t y = q8s::uniform(blockIdx.y), r = K == 3u ? y : y * 2u, from = K == 3u ? y : 0u;
    shift(k.a.in.x, k.x, r), shift(k.a.qd, k.qd, r), shift(k.a.in.y[0], k.y[0], r), shift(k.a.in.y[1], k.y[1], r), shift(k.a.in.y[2], k.y[2], r);
    rmi_in<2u, 16u>(k, part, from);
}
template <uint32_t K> __device__ __forceinline__ void rmi_val_pairs(const RmValKA& args) {
    __shared__ float part[2u * kParts * 64u];
    RmValKA k = args;
    const uint32_t y = q8s::uniform(blockIdx.y), r = K == 3u ? y : y * 2u, from = K == 3u ? y : 0u;
    shift(k.a.lat, k.lat, r), shift(k.a.gate, k.gate, r), shift(k.a.o, k.o, r);
    rmi_val<2u, 8u>(k, part, from);
}
}  // namespace
// One row: arguments, grid and results of vj_hy41_lin_in4, sixteen waves a group instead of four.
extern "C" __global__ __launch_bounds__(1024, 1) __attribute__((amdgpu_num_vgpr(48))) void vj_hy41_lin_in16(LinInKA args) {
    __shared__ float part[kParts * 64u];
    const RmInKA k = {args, 0u, 0u, {}};
    rmi_in<1u, 16u>(k, part);
}
RM_K(vj_hy41_rmi_in4_k2, 1024, 48, RmInKA) { __shared__ float part[2u * kParts * 64u]; const RmInKA k = args; rmi_in<2u, 16u>(k, part); }
RM_K(vj_hy41_rmi_in4_k3, 1024, 48, RmInKA) { rmi_in_pairs<3u>(args); }
RM_K(vj_hy41_rmi_in4_k4, 1024, 48, RmInKA) { rmi_in_pairs<4u>(args); }
RM_K(vj_hy41_rmi_val_k2, 512, 40, RmValKA) { __shared__ float part[2u * kParts * 64u]; const RmValKA k = args; rmi_val<2u, 8u>(k, part); }
RM_K(vj_hy41_rmi_val_k3, 512, 40, RmValKA) { rmi_val_pairs<3u>(args); }
RM_K(vj_hy41_rmi_val_k4, 512, 40, RmValKA) { rmi_val_pairs<4u>(args); }
