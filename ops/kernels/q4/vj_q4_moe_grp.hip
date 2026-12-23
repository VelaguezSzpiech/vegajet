// SPDX-License-Identifier: AGPL-3.0-only
// Grouped-by-expert MoE kernels for batched multi-chat decode (M=2..24) & prefill (chunk <= 32):
//   1. vj_q4_moe_plan:     groups all (m, slot) picks by expert_id + appends shared expert chunks of 4!
//   2. vj_q4_moe_up_grp_*: streams each unique expert (and shared expert) ONCE across up to 4 tokens!
//   3. vj_q4_moe_dn_grp_*: streams each unique expert down weight ONCE across up to 4 tokens (zero atomics!).
//   4. vj_q4_moe_reduce:   deterministic 9-slot reduction into blk_out[M, 2048].
#include "ops/kernels/q4/q4_dev.hiph"

using namespace vegajet::q4;

namespace {

__device__ __forceinline__ float lo_h16(uint32_t dm) { return f16_bits_to_f32(uint16_t(dm & 0xFFFFu)); }
__device__ __forceinline__ float hi_h16(uint32_t dm) { return f16_bits_to_f32(uint16_t(dm >> 16)); }

template <uint32_t Fmt>
__device__ __forceinline__ float dot32_any(
    const uint4& w0, const uint4& w1, uint32_t wh0, uint32_t wh1, uint32_t dm,
    const uint4& x0, const uint4& x1, float xd, int32_t packed_xs) {
    if constexpr (Fmt == kWFmtQ8) {
        return (lo_h16(dm) * xd) * static_cast<float>(dot16_q8_i32(w0, x0) + dot16_q8_i32(w1, x1));
    } else if constexpr (Fmt == kWFmtQ4) {
        return (lo_h16(dm) * xd) * static_cast<float>(dot32_q4_i32(w0, x0, x1, packed_xs));
    } else if constexpr (Fmt == kWFmtQ4K) {
        const int32_t dot = dot32_u4_i32(w0, x0, x1);
        return fmaf(lo_h16(dm) * xd, static_cast<float>(dot), (hi_h16(dm) * xd) * static_cast<float>(xs_sum32(packed_xs)));
    } else if constexpr (Fmt == kWFmtQ5K) {
        const int32_t dot = dot32_u5_i32(w0, wh0, x0, x1);
        return fmaf(lo_h16(dm) * xd, static_cast<float>(dot), (hi_h16(dm) * xd) * static_cast<float>(xs_sum32(packed_xs)));
    } else {
        // kWFmtQ6K
        const int32_t d_lo = dot16_q6_i32(w0.x, w0.y, wh0, x0, xs_lo16(packed_xs));
        const int32_t d_hi = dot16_q6_i32(w0.z, w0.w, wh1, x1, xs_hi16(packed_xs));
        return fmaf(lo_h16(dm) * xd, static_cast<float>(d_lo), (hi_h16(dm) * xd) * static_cast<float>(d_hi));
    }
}

template <uint32_t Fmt>
__device__ __forceinline__ void load_w32(
    Srd swq, Srd swh, Srd swd, uint32_t row, uint32_t cols, uint32_t g,
    uint4& w0, uint4& w1, uint32_t& wh0, uint32_t& wh1, uint32_t& dm) {
    const uint32_t nb = cols >> 5;
    if constexpr (Fmt == kWFmtQ8) {
        w0 = buf_ld<uint4, 3>(swq, g << 5, row * cols);
        w1 = buf_ld<uint4, 3>(swq, (g << 5) + 16u, row * cols);
        dm = buf_ld<uint16_t, 3>(swd, g << 1, row * (nb << 1));
        wh0 = wh1 = 0u;
    } else if constexpr (Fmt == kWFmtQ4) {
        w0 = buf_ld<uint4, 3>(swq, g << 4, row * (cols >> 1));
        dm = buf_ld<uint16_t, 3>(swd, g << 1, row * (nb << 1));
        wh0 = wh1 = 0u;
    } else if constexpr (Fmt == kWFmtQ4K) {
        w0 = buf_ld<uint4, 3>(swq, g << 4, row * (cols >> 1));
        dm = buf_ld<uint32_t, 3>(swd, g << 2, row * (nb << 2));
        wh0 = wh1 = 0u;
    } else if constexpr (Fmt == kWFmtQ5K) {
        w0 = buf_ld<uint4, 3>(swq, g << 4, row * (cols >> 1));
        wh0 = buf_ld<uint32_t, 3>(swh, g << 2, row * (cols >> 3));
        dm = buf_ld<uint32_t, 3>(swd, g << 2, row * (nb << 2));
        wh1 = 0u;
    } else {
        // kWFmtQ6K
        w0 = buf_ld<uint4, 3>(swq, g << 4, row * (cols >> 1));
        const uint2 h2 = buf_ld<uint2, 3>(swh, g << 3, row * (cols >> 2));
        wh0 = h2.x; wh1 = h2.y;
        dm = buf_ld<uint32_t, 3>(swd, g << 2, row * (nb << 2));
    }
}

template <uint32_t Fmt>
constexpr uint32_t row_q_bytes(uint32_t cols) { return (Fmt == kWFmtQ8) ? cols : (cols >> 1); }
template <uint32_t Fmt>
constexpr uint32_t row_h_bytes(uint32_t cols) { return (Fmt == kWFmtQ6K) ? (cols >> 2) : (Fmt == kWFmtQ5K ? (cols >> 3) : 0u); }
template <uint32_t Fmt>
constexpr uint32_t row_d_bytes(uint32_t cols) { return (Fmt == kWFmtQ8 || Fmt == kWFmtQ4) ? ((cols >> 5) << 1) : ((cols >> 5) << 2); }

template <uint32_t V> struct FmtTag { static constexpr uint32_t value = V; };

}  // namespace

// 1. Parallel 1-WG MoE Task Planner: groups top_idx[M, top_k] by expert_id (up to 4 tokens per task)
//    + appends ceil(M/4) shared-expert tasks (expert_id = 0xFFFFu, slot = 8)!
// Grid: (1), block: 256 threads. One thread per pick, not a scan of
// all picks per expert. The top-k router selects distinct IDs in each
// row, so each bit has one writer and addition is equivalent to OR.
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_plan(const MoePlanKA a) {
    static_assert(kMaxBatch <= 32 && kMaxBatch*kTopK <= 256);
    __shared__ uint32_t mask[256], s_ntasks;
    __shared__ uint8_t slot[256][kMaxBatch + 4]; // odd stride in dwords
    const uint32_t tid = threadIdx.x;
    const bool active = tid < a.M * a.top_k;
    const uint32_t e = active ? VJ_GLOBAL_PTR(const uint32_t, a.top_idx)[tid] : 0u;
    const uint32_t m = a.top_k == 8u ? tid >> 3 : tid / a.top_k;
    mask[tid] = 0;
    if (!tid) s_ntasks = 0;
    __syncthreads();
    if (active && e < a.n_experts) {
        slot[e][m] = uint8_t(tid - m*a.top_k);
        atomicAdd(&mask[e], 1u << m);
    }
    __syncthreads();
    MoeTask* dst = VJ_GLOBAL_PTR(MoeTask, a.tasks);
    if (active && e < a.n_experts) {
        const uint32_t lower = (1u << m) - 1u;
        const uint32_t rows = mask[e];
        // Every fourth member emits a task. Preserve ascending row order
        // within each expert even if waves reach the atomics out of order.
        if ((__builtin_popcount(rows & lower) & 3) == 0) {
            uint32_t rest = rows & ~lower;
            MoeTask task{};
            task.expert_id = e;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                if (rest) {
                    const uint32_t row = __builtin_ctz(rest);
                    task.m[j] = uint8_t(row);
                    task.slot[j] = slot[e][row];
                    ++task.count;
                    rest &= rest - 1u;
                }
            }
            dst[atomicAdd(&s_ntasks, 1u)] = task;
        }
    }
    __syncthreads();

    // Append shared-expert tasks (chunks of 4 rows)
    const uint32_t n_sh = (a.M + 3u) >> 2;
    if (tid < n_sh) {
        const uint32_t m0 = tid << 2;
        const uint32_t c = (a.M - m0) < 4u ? (a.M - m0) : 4u;
        const uint32_t idx = atomicAdd(&s_ntasks, 1u);
        MoeTask tk{0xFFFFu, uint8_t(c),
                   {uint8_t(m0), uint8_t(m0 + 1u), uint8_t(m0 + 2u), uint8_t(m0 + 3u)},
                   {8u, 8u, 8u, 8u}, {0, 0, 0}};
        dst[idx] = tk;
    }
    __syncthreads();

    if (tid == 0u) VJ_GLOBAL_PTR(uint32_t, a.n_tasks)[0] = s_ntasks;
}

// 2. Grouped MoE + Shared GateUp + SiLU(gate)*up + Q8/xs Quantize!
// Grid: (ff / 32, max_tasks), block: 256 threads.
// Streams each unique expert's gate+up weights ONCE across up to 4 tokens in LDS (10.24 KB)!
template <uint32_t ExpFmt, uint32_t ShFmt>
__device__ __forceinline__ void moe_up_grp_impl(const MoeGrpUpKA& a) {
    __shared__ uint4 s_xq[4u * 128u];   // 4 * 2048 B = 8192 B
    __shared__ float s_xd[4u * 64u];    // 1024 B
    __shared__ int32_t s_xs[4u * 64u];  // 1024 B
    __shared__ float s_h[4u * 32u];     // 512 B (total LDS = 10.77 KB <= 16 KB!)
    __shared__ MoeTask s_tk;

    const uint32_t by = blockIdx.y;
    const uint32_t n_tasks = VJ_GLOBAL_PTR(const uint32_t, a.n_tasks)[0];
    if (by >= n_tasks) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t grp = blockIdx.x;
    if (grp * 32u >= a.ff) return;

    if (tid == 0u) s_tk = VJ_GLOBAL_PTR(const MoeTask, a.tasks)[by];
    __syncthreads();
    const uint32_t cnt = s_tk.count;

    // Stage cnt (1..4) token activations into LDS
#pragma unroll 1
    for (uint32_t t = 0u; t < cnt; ++t) {
        const uint32_t m = s_tk.m[t];
        const uint4* xq = reinterpret_cast<const uint4*>(VJ_GLOBAL_PTR(const int8_t, a.xq) + uint64_t(m) * kD);
        const float* xd = VJ_GLOBAL_PTR(const float, a.xd) + uint64_t(m) * 64u;
        const int32_t* xs = VJ_GLOBAL_PTR(const int32_t, a.xs) + uint64_t(m) * 64u;
        if (tid < 128u) s_xq[t * 128u + tid] = xq[tid];
        if (tid < 64u) { s_xd[t * 64u + tid] = xd[tid]; s_xs[t * 64u + tid] = xs[tid]; }
    }
    __syncthreads();

    const uint32_t mat_rows = 2u * a.ff;
    auto run_fmt = [&](auto fmt_tag, const void* wq_p, const void* wh_p, const void* wd_p) {
        constexpr uint32_t F = decltype(fmt_tag)::value;
        const Srd swq = make_srd(wq_p, mat_rows * row_q_bytes<F>(kD));
        const Srd swd = make_srd(wd_p, mat_rows * row_d_bytes<F>(kD));
        const Srd swh = row_h_bytes<F>(kD) ? make_srd(wh_p, mat_rows * row_h_bytes<F>(kD)) : swd;
#pragma unroll 1
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t loc = (it << 2) + wave;
            const uint32_t r_g = grp * 32u + loc;
            const uint32_t r_u = a.ff + r_g;
            // Keep the four-way reduction tree, but don't dot padded copies of token 0.
            float g_acc[4]{}, u_acc[4]{};
            {
                uint4 w0, w1; uint32_t wh0, wh1, dm;
                load_w32<F>(swq, swh, swd, r_g, kD, lane, w0, w1, wh0, wh1, dm);
                Q4_SCHED_BARRIER();
#pragma unroll 1
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const uint4 x0 = s_xq[t * 128u + (lane << 1)];
                    const uint4 x1 = s_xq[t * 128u + ((lane << 1) | 1u)];
                    g_acc[t] = dot32_any<F>(w0, w1, wh0, wh1, dm, x0, x1, s_xd[t * 64u + lane], s_xs[t * 64u + lane]);
                    Q4_SCHED_BARRIER();
                }
            }
            {
                uint4 w0, w1; uint32_t wh0, wh1, dm;
                load_w32<F>(swq, swh, swd, r_u, kD, lane, w0, w1, wh0, wh1, dm);
                Q4_SCHED_BARRIER();
#pragma unroll 1
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const uint4 x0 = s_xq[t * 128u + (lane << 1)];
                    const uint4 x1 = s_xq[t * 128u + ((lane << 1) | 1u)];
                    u_acc[t] = dot32_any<F>(w0, w1, wh0, wh1, dm, x0, x1, s_xd[t * 64u + lane], s_xs[t * 64u + lane]);
                    Q4_SCHED_BARRIER();
                }
            }
            vjred::sum<4u>(g_acc, 64u, lane);
            vjred::sum<4u>(u_acc, 64u, lane);
            if (lane < cnt) s_h[lane * 32u + loc] = silu_dev(g_acc[0]) * u_acc[0];
        }
    };

    if (s_tk.expert_id == 0xFFFFu) {
        run_fmt(FmtTag<ShFmt>{}, VJ_GLOBAL_PTR(const void, a.sh_wq), VJ_GLOBAL_PTR(const void, a.sh_wh), VJ_GLOBAL_PTR(const void, a.sh_wd));
    } else {
        const uint64_t e = s_tk.expert_id;
        const uint64_t q_off = e * uint64_t(mat_rows) * row_q_bytes<ExpFmt>(kD);
        const uint64_t h_off = e * uint64_t(mat_rows) * row_h_bytes<ExpFmt>(kD);
        const uint64_t d_off = e * uint64_t(mat_rows) * row_d_bytes<ExpFmt>(kD);
        run_fmt(FmtTag<ExpFmt>{},
                VJ_GLOBAL_PTR(const uint8_t, a.exp_wq) + q_off,
                VJ_GLOBAL_PTR(const uint8_t, a.exp_wh) + h_off,
                VJ_GLOBAL_PTR(const uint8_t, a.exp_wd) + d_off);
    }
    __syncthreads();

    if (tid < 64u) {
        const bool active = tid < 32u;
#pragma unroll 1
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint64_t slot_off = (uint64_t(s_tk.m[t]) * 9u + s_tk.slot[t]) * a.ff;
            const uint64_t grp_off = (slot_off >> 5) + grp;
            quant32_halfwave(active ? s_h[t * 32u + tid] : 0.0f,
                             active ? (VJ_GLOBAL_PTR(int8_t, a.h_xq) + slot_off + grp * 32u + tid) : nullptr,
                             tid == 0u ? (VJ_GLOBAL_PTR(float, a.h_xd) + grp_off) : nullptr,
                             tid == 0u ? (VJ_GLOBAL_PTR(int32_t, a.h_xs) + grp_off) : nullptr);
        }
    }
}

// 2b. HIGH-OCCUPANCY Grouped MoE + Shared GateUp -> L2-hot float h_f32[M, 9, ff]!
// Grid: (ff / (4 * passes), max_tasks). Short checks use one pass per wave;
// prefill reuses the activation for two passes when there are many tasks.
// ZERO LDS, ZERO barriers: reads MoeTask via 128-bit scalar load, L1D-cached activations,
// and overlaps gate+up HBM loads before first wait! Bit-exact vs vj_q4_moe_up_hiocc_*!
// Prefill tile: eight waves share the same four inputs, retaining the
// two-pass grid but issuing all eight weight pairs in one pass.
template <uint32_t ExpFmt, uint32_t ShFmt, bool Check = false, uint32_t Waves = 4>
__device__ __forceinline__ void moe_up_grp_f32_impl(const MoeGrpUpKA& a) {
    const uint32_t by = blockIdx.y;
    const uint32_t n_tasks = Q4_UNIFORM(VJ_GLOBAL_PTR(const uint32_t, a.n_tasks)[0]);
    if (by >= n_tasks) return;

    const uint32_t passes = Check || a.single_pass ? 1u : 2u;
    const uint32_t base = blockIdx.x * passes * Waves;
    if (base >= a.ff) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;

    // 128-bit uniform load of 16-byte MoeTask into registers (zero LDS, zero scratch!)
    const uint4 raw = reinterpret_cast<const uint4*>(VJ_GLOBAL_PTR(const MoeTask, a.tasks))[by];
    const uint32_t expert_id = Q4_UNIFORM(raw.x);
    const uint32_t cnt = Q4_UNIFORM(raw.y & 0xFFu);
    const uint32_t m_pack = Q4_UNIFORM((raw.y >> 8) | (raw.z << 24));
    const uint32_t s_pack = Q4_UNIFORM((raw.z >> 8) | (raw.w << 24));

    const uint32_t mat_rows = 2u * a.ff;
    const Srd sxq = make_srd(VJ_GLOBAL_PTR(const void, a.xq), kMaxBatch * kD);
    const Srd sxd = make_srd(VJ_GLOBAL_PTR(const void, a.xd), kMaxBatch * 256u);
    const Srd sxs = make_srd(VJ_GLOBAL_PTR(const void, a.xs), kMaxBatch * 256u);
    float* h_all = VJ_GLOBAL_PTR(float, a.h_xq);
    const uint32_t voff_x = lane << 5;
    const uint32_t voff_xd = lane << 2;

    __shared__ uint4 x[4][128];
    __shared__ float d[4][64];
    __shared__ int32_t sums[4][64];
    auto run_fmt = [&](auto fmt_tag, const void* wq_p, const void* wh_p, const void* wd_p) {
        constexpr uint32_t F = decltype(fmt_tag)::value;
        const Srd swq = make_srd(wq_p, mat_rows * row_q_bytes<F>(kD));
        const Srd swd = make_srd(wd_p, mat_rows * row_d_bytes<F>(kD));
        const Srd swh = row_h_bytes<F>(kD) ? make_srd(wh_p, mat_rows * row_h_bytes<F>(kD)) : swd;

        if constexpr (Check) {
            // One weight pair per wave. Keep the four activation blocks in
            // LDS, not in registers, while the two products are in flight.
            const uint32_t r = base + wave;
            if (wave < cnt) {
                const uint32_t m = (m_pack >> (wave*8)) & 255u;
                x[wave][lane] = buf_ld<uint4>(sxq, lane*16, m*kD);
                x[wave][lane+64] = buf_ld<uint4>(sxq, lane*16, m*kD+1024);
                d[wave][lane] = buf_ld<float>(sxd, voff_xd, m*256);
                if constexpr (F != kWFmtQ8) sums[wave][lane] = buf_ld<int32_t>(sxs, voff_xd, m*256);
            }
            Q4_SCHED_BARRIER();
            uint4 g0, g1, u0, u1; uint32_t gh, gh1, gd, uh, uh1, ud;
            load_w32<F>(swq, swh, swd, r, kD, lane, g0, g1, gh, gh1, gd);
            load_w32<F>(swq, swh, swd, r+a.ff, kD, lane, u0, u1, uh, uh1, ud);
            __syncthreads();
#pragma unroll 1
            for (uint32_t t=0; t<cnt; ++t) {
                const uint4 a0=x[t][lane*2], a1=x[t][lane*2+1];
                const int32_t sum = F == kWFmtQ8 ? 0 : sums[t][lane];
                const float g = vjred::sum64_dpp(dot32_any<F>(g0,g1,gh,gh1,gd,a0,a1,d[t][lane],sum));
                const float u = vjred::sum64_dpp(dot32_any<F>(u0,u1,uh,uh1,ud,a0,a1,d[t][lane],sum));
                const uint32_t m=(m_pack >> (t*8)) & 255u, slot=(s_pack >> (t*8)) & 255u;
                if (!lane) h_all[(m*9u+slot)*a.ff+r] = silu_dev(g)*u;
            }
            return;
        }
        if (cnt == 1u) {
            // Fast 1-token path (most routed tasks at M=4!): load x ONCE across both iters!
            const uint32_t m0 = Q4_UNIFORM(m_pack & 0xFFu);
            const uint32_t sl0 = Q4_UNIFORM(s_pack & 0xFFu);
            const uint32_t x_so = Q4_UNIFORM(m0 * kD);
            const uint32_t xd_so = Q4_UNIFORM(m0 * 256u);
            const uint4 x0 = buf_ld<uint4>(sxq, voff_x, x_so);
            const uint4 x1 = buf_ld<uint4>(sxq, voff_x, x_so + 16u);
            const float xd = buf_ld<float>(sxd, voff_xd, xd_so);
            const int32_t xs = (F == kWFmtQ8) ? 0 : buf_ld<int32_t>(sxs, voff_xd, xd_so);
            float* h_out = h_all + (uint64_t(m0) * 9u + sl0) * a.ff;
#pragma unroll 1
            for (uint32_t it = 0u; it < passes; ++it) {
                const uint32_t r_g = Q4_UNIFORM(base + (it << 2) + wave);
                const uint32_t r_u = Q4_UNIFORM(a.ff + r_g);
                float g_acc, u_acc;
                if constexpr (F == kWFmtQ8) {
                    uint4 w0, w1; uint32_t wh0, wh1, dm;
                    load_w32<F>(swq, swh, swd, r_g, kD, lane, w0, w1, wh0, wh1, dm);
                    Q4_SCHED_BARRIER();
                    g_acc = dot32_any<F>(w0, w1, wh0, wh1, dm, x0, x1, xd, xs);
                    Q4_SCHED_BARRIER();
                    load_w32<F>(swq, swh, swd, r_u, kD, lane, w0, w1, wh0, wh1, dm);
                    Q4_SCHED_BARRIER();
                    u_acc = dot32_any<F>(w0, w1, wh0, wh1, dm, x0, x1, xd, xs);
                } else {
                    uint4 wg0, wg1, wu0, wu1; uint32_t whg0, whg1, dmg, whu0, whu1, dmu;
                    load_w32<F>(swq, swh, swd, r_g, kD, lane, wg0, wg1, whg0, whg1, dmg);
                    load_w32<F>(swq, swh, swd, r_u, kD, lane, wu0, wu1, whu0, whu1, dmu);
                    Q4_SCHED_BARRIER();
                    g_acc = dot32_any<F>(wg0, wg1, whg0, whg1, dmg, x0, x1, xd, xs);
                    u_acc = dot32_any<F>(wu0, wu1, whu0, whu1, dmu, x0, x1, xd, xs);
                }
                g_acc = vjred::sum64_dpp(g_acc);
                u_acc = vjred::sum64_dpp(u_acc);
                if (lane == 0u) h_out[r_g] = silu_dev(g_acc) * u_acc;
            }
            return;
        }

        // Batched 2..4 token path: Q8 reduces gate first; packed weights fit as a pair.
#pragma unroll 1
        for (uint32_t it = 0u; it < passes; ++it) {
            const uint32_t r_g = Q4_UNIFORM(base + (it << 2) + wave);
            const uint32_t r_u = Q4_UNIFORM(a.ff + r_g);
            float g_val;
            float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (F == kWFmtQ8) {
                float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                {
                    uint4 w0, w1; uint32_t wh0, wh1, dm;
                    load_w32<F>(swq, swh, swd, r_g, kD, lane, w0, w1, wh0, wh1, dm);
#pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        if (t < cnt) {
                            const uint32_t mt = Q4_UNIFORM((m_pack >> (t << 3)) & 0xFFu);
                            const uint32_t x_so = Q4_UNIFORM(mt * kD);
                            const uint4 x0 = buf_ld<uint4>(sxq, voff_x, x_so);
                            const uint4 x1 = buf_ld<uint4>(sxq, voff_x, x_so + 16u);
                            const float xd = buf_ld<float>(sxd, voff_xd, Q4_UNIFORM(mt * 256u));
                            Q4_SCHED_BARRIER();
                            g_acc[t] = dot32_any<F>(w0, w1, wh0, wh1, dm, x0, x1, xd, 0);
                        }
                    }
                }
                vjred::sum<4u>(g_acc, 64u, lane);
                g_val = g_acc[0];
                {
                    uint4 w0, w1; uint32_t wh0, wh1, dm;
                    load_w32<F>(swq, swh, swd, r_u, kD, lane, w0, w1, wh0, wh1, dm);
#pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        if (t < cnt) {
                            const uint32_t mt = Q4_UNIFORM((m_pack >> (t << 3)) & 0xFFu);
                            const uint32_t x_so = Q4_UNIFORM(mt * kD);
                            const uint4 x0 = buf_ld<uint4>(sxq, voff_x, x_so);
                            const uint4 x1 = buf_ld<uint4>(sxq, voff_x, x_so + 16u);
                            const float xd = buf_ld<float>(sxd, voff_xd, Q4_UNIFORM(mt * 256u));
                            Q4_SCHED_BARRIER();
                            u_acc[t] = dot32_any<F>(w0, w1, wh0, wh1, dm, x0, x1, xd, 0);
                        }
                    }
                }
            } else {
                // Issue BOTH gate AND up weights back-to-back before first wait!
                // Reuse each token's activation for both dots. Reduce the two
                // vectors separately to preserve the one-row addition tree.
                uint4 wg0, wg1, wu0, wu1; uint32_t whg0, whg1, dmg, whu0, whu1, dmu;
                load_w32<F>(swq, swh, swd, r_g, kD, lane, wg0, wg1, whg0, whg1, dmg);
                load_w32<F>(swq, swh, swd, r_u, kD, lane, wu0, wu1, whu0, whu1, dmu);
#pragma unroll 1
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const uint32_t mt = Q4_UNIFORM((m_pack >> (t << 3)) & 0xFFu);
                    const uint32_t x_so = Q4_UNIFORM(mt * kD);
                    const uint32_t xd_so = Q4_UNIFORM(mt * 256u);
                    const uint4 x0 = buf_ld<uint4>(sxq, voff_x, x_so);
                    const uint4 x1 = buf_ld<uint4>(sxq, voff_x, x_so + 16u);
                    const float xd = buf_ld<float>(sxd, voff_xd, xd_so);
                    const int32_t xs = buf_ld<int32_t>(sxs, voff_xd, xd_so);
                    Q4_SCHED_BARRIER();
                    const float gate = dot32_any<F>(wg0, wg1, whg0, whg1, dmg, x0, x1, xd, xs);
                    const float up = dot32_any<F>(wu0, wu1, whu0, whu1, dmu, x0, x1, xd, xs);
                    const float g = vjred::sum64_dpp(gate);
                    const float u = vjred::sum64_dpp(up);
                    const uint32_t slot = Q4_UNIFORM((s_pack >> (t << 3)) & 0xFFu);
                    if (lane == 0u) h_all[(mt * 9u + slot) * a.ff + r_g] = silu_dev(g) * u;
                }
                continue;
            }
            vjred::sum<4u>(u_acc, 64u, lane);
            if (lane < cnt) {
                const uint32_t ml = (m_pack >> (lane << 3)) & 0xFFu;
                const uint32_t sl = (s_pack >> (lane << 3)) & 0xFFu;
                h_all[(uint64_t(ml) * 9u + sl) * a.ff + r_g] = silu_dev(g_val) * u_acc[0];
            }
        }
    };

    if (expert_id == 0xFFFFu) {
        run_fmt(FmtTag<ShFmt>{}, VJ_GLOBAL_PTR(const void, a.sh_wq), VJ_GLOBAL_PTR(const void, a.sh_wh), VJ_GLOBAL_PTR(const void, a.sh_wd));
    } else {
        const uint64_t e = expert_id;
        const uint64_t q_off = e * uint64_t(mat_rows) * row_q_bytes<ExpFmt>(kD);
        const uint64_t h_off = e * uint64_t(mat_rows) * row_h_bytes<ExpFmt>(kD);
        const uint64_t d_off = e * uint64_t(mat_rows) * row_d_bytes<ExpFmt>(kD);
        run_fmt(FmtTag<ExpFmt>{},
                VJ_GLOBAL_PTR(const uint8_t, a.exp_wq) + q_off,
                VJ_GLOBAL_PTR(const uint8_t, a.exp_wh) + h_off,
                VJ_GLOBAL_PTR(const uint8_t, a.exp_wd) + d_off);
    }
}

// 3. Grouped MoE + Shared Down GEMV: streams each unique expert's down weights ONCE across up to 4 tokens!
// TP3 shards have only 5 or 6 blocks per row: 8 lanes/row, 32 rows/WG. Full width uses 16 lanes.
template <uint32_t ExpFmt, uint32_t ShFmt>
__device__ __forceinline__ void moe_dn_grp_impl(const MoeGrpDownKA& a) {
    __shared__ uint4 s_hq[4u * 32u];   // 2048 B
    __shared__ float s_hd[4u * 16u];   // 256 B
    __shared__ int32_t s_hs[4u * 16u]; // 256 B
    __shared__ MoeTask s_tk;

    const uint32_t by = blockIdx.y;
    const uint32_t n_tasks = VJ_GLOBAL_PTR(const uint32_t, a.n_tasks)[0];
    if (by >= n_tasks) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wg = blockIdx.x;
    if (tid == 0u) s_tk = VJ_GLOBAL_PTR(const MoeTask, a.tasks)[by];
    __syncthreads();
    const uint32_t cnt = s_tk.count;
    const uint32_t nb = a.ff >> 5;
    const uint32_t n16 = a.ff >> 4;

#pragma unroll 1
    for (uint32_t t = 0u; t < cnt; ++t) {
        const uint32_t m = s_tk.m[t], sl = s_tk.slot[t];
        const uint64_t off = (uint64_t(m) * 9u + sl);
        const uint4* hq = reinterpret_cast<const uint4*>(VJ_GLOBAL_PTR(const int8_t, a.h_xq) + off * a.ff);
        const float* hd = VJ_GLOBAL_PTR(const float, a.h_xd) + off * nb;
        const int32_t* hs = VJ_GLOBAL_PTR(const int32_t, a.h_xs) + off * nb;
        if (tid < n16) s_hq[t * 32u + tid] = hq[tid];
        if (tid < nb) { s_hd[t * 16u + tid] = hd[tid]; s_hs[t * 16u + tid] = hs[tid]; }
    }
    __syncthreads();

    const bool narrow = a.ff <= 256u;
    const uint32_t g = tid & (narrow ? 7u : 15u);
    const uint32_t row = ((wg << 8) + tid) >> (narrow ? 3u : 4u);
    if (row >= kD) return;

    auto run_fmt = [&](auto fmt_tag, const void* wq_p, const void* wh_p, const void* wd_p) {
        constexpr uint32_t F = decltype(fmt_tag)::value;
        const Srd swq = make_srd(wq_p, kD * row_q_bytes<F>(a.ff));
        const Srd swd = make_srd(wd_p, kD * row_d_bytes<F>(a.ff));
        const Srd swh = row_h_bytes<F>(a.ff) ? make_srd(wh_p, kD * row_h_bytes<F>(a.ff)) : swd;
        uint4 w0, w1; uint32_t wh0, wh1, dm;
        // Rows vary within the wave. Flatten into the vector block offset
        // to avoid a scalar-address waterfall for each of the eight rows.
        const uint32_t block = row * nb + g;
        if (g < nb) load_w32<F>(swq, swh, swd, 0u, a.ff, block, w0, w1, wh0, wh1, dm);
        Q4_SCHED_BARRIER();
#pragma unroll 1
        for (uint32_t t = 0u; t < cnt; ++t) {
            float part = 0.0f;
            if (g < nb) {
                const uint4 x0 = s_hq[t * 32u + (g << 1)];
                const uint4 x1 = s_hq[t * 32u + ((g << 1) | 1u)];
                part = dot32_any<F>(w0, w1, wh0, wh1, dm, x0, x1, s_hd[t * 16u + g], s_hs[t * 16u + g]);
            }
            const float val = narrow ? vjred::sum8_dpp(part) : sum16_dpp(part);  // vj_q4_moe_reduce applies the weight
            if (g == 0u) {
                const uint64_t dst_off = (uint64_t(s_tk.m[t]) * 9u + s_tk.slot[t]) * kD + row;
                VJ_GLOBAL_PTR(float, a.slot_out)[dst_off] = val;
            }
            Q4_SCHED_BARRIER();
        }
    };

    if (s_tk.expert_id == 0xFFFFu) {
        run_fmt(FmtTag<ShFmt>{}, VJ_GLOBAL_PTR(const void, a.sh_wq), VJ_GLOBAL_PTR(const void, a.sh_wh), VJ_GLOBAL_PTR(const void, a.sh_wd));
    } else {
        const uint64_t e = s_tk.expert_id;
        const uint64_t q_off = e * uint64_t(kD) * row_q_bytes<ExpFmt>(a.ff);
        const uint64_t h_off = e * uint64_t(kD) * row_h_bytes<ExpFmt>(a.ff);
        const uint64_t d_off = e * uint64_t(kD) * row_d_bytes<ExpFmt>(a.ff);
        run_fmt(FmtTag<ExpFmt>{},
                VJ_GLOBAL_PTR(const uint8_t, a.exp_wq) + q_off,
                VJ_GLOBAL_PTR(const uint8_t, a.exp_wh) + h_off,
                VJ_GLOBAL_PTR(const uint8_t, a.exp_wd) + d_off);
    }
}

// 3b. HIGH-OCCUPANCY Grouped MoE + Shared Down GEMV from L2-hot float h_f32[M, 9, ff]!
// Grid: (kD / (ff <= 256 ? 128 : 64), max_tasks), block: 256 threads (5x fewer WGs than 32-row!).
// Issues row-pair 0 HBM weight loads FIRST, quantizes h_f32 into LDS while weights fly from HBM
// (1 barrier total, zero MoeTask barrier), then dots 2 rows/iter reusing each LDS activation load!
// Bit-exact vs vj_q4_moe_down_f32_* and vj_q4_slots_*!
template <uint32_t ExpFmt, uint32_t ShFmt, bool Check = false, bool ParallelPlan = false>
__device__ __forceinline__ void moe_dn_grp_f32_impl(const MoeGrpDownKA& a) {
    __shared__ uint4 s_hq[4u * 32u];   // 2048 B
    __shared__ float s_hd[4u * 16u];   // 256 B
    __shared__ int32_t s_hs[4u * 16u]; // 256 B

    const uint32_t by = blockIdx.y;
    const uint32_t n_tasks = Q4_UNIFORM(VJ_GLOBAL_PTR(const uint32_t, a.n_tasks)[0]);
    if (!ParallelPlan && by >= n_tasks) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wg = blockIdx.x;

    // The short-check grid is bounded by the allocated task capacity.
    // Fetch its descriptor alongside the count. Ignore every stale tail
    // entry before using any field as a weight or activation offset.
    const uint4 raw = reinterpret_cast<const uint4*>(VJ_GLOBAL_PTR(const MoeTask, a.tasks))[by];
    if constexpr (ParallelPlan) {
        if ((by >= n_tasks) | ((raw.x | raw.y | raw.z | raw.w) == 0)) return;
    }
    const uint32_t expert_id = Q4_UNIFORM(raw.x);
    const uint32_t cnt = Q4_UNIFORM(raw.y & 0xFFu);
    const uint32_t m_pack = Q4_UNIFORM((raw.y >> 8) | (raw.z << 24));
    const uint32_t s_pack = Q4_UNIFORM((raw.z >> 8) | (raw.w << 24));

    const bool narrow = Check || a.ff <= 256u;
    const uint32_t nb = a.ff >> 5;
    const uint32_t rows_per_pass = narrow ? 32u : 16u;
    // TP check: four wave quartets each quantize one token, then all
    // sixteen waves share the tile for a single pass over 128 outputs.
    const uint32_t token = Q4_UNIFORM(tid >> 8), k = tid & 255u;
    float activation = 0.f;
    if constexpr (Check) {
        if (token < cnt && k < a.ff) {
            const uint32_t m = (m_pack >> (token*8u)) & 255u;
            const uint32_t slot = (s_pack >> (token*8u)) & 255u;
            activation = VJ_GLOBAL_PTR(const float, a.h_xq)[(m*9u+slot)*a.ff+k];
        }
        Q4_SCHED_BARRIER();
    }

    // Stage & quantize cnt (1..4) tokens of L2-hot h_f32 into 2.5 KB LDS ONCE for all 4 row passes!
    if constexpr (!Check) {
        const float* hf_all = VJ_GLOBAL_PTR(const float, a.h_xq);
        int8_t* s_hq_i8 = reinterpret_cast<int8_t*>(s_hq);
        const uint32_t hwave = tid >> 5;
        const uint32_t hlane = tid & 31u;
#pragma unroll 1
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint32_t mt = Q4_UNIFORM((m_pack >> (t << 3)) & 0xFFu);
            const uint32_t slt = Q4_UNIFORM((s_pack >> (t << 3)) & 0xFFu);
            const float* hf = hf_all + (uint64_t(mt) * 9u + slt) * a.ff;
            const uint32_t n_passes = narrow ? 1u : 2u;
#pragma unroll 1
            for (uint32_t p = 0u; p < n_passes; ++p) {
                const uint32_t gb = (p << 3) + hwave;
                const bool act = gb < nb;
                quant32_halfwave(act ? hf[gb * 32u + hlane] : 0.0f,
                                 act ? &s_hq_i8[t * 512u + gb * 32u + hlane] : nullptr,
                                 (act && hlane == 0u) ? &s_hd[t * 16u + gb] : nullptr,
                                 (act && hlane == 0u) ? &s_hs[t * 16u + gb] : nullptr);
            }
        }
    }
    if constexpr (!Check) __syncthreads();

    const uint32_t g = tid & (narrow ? 7u : 15u);
    const uint32_t r_loc = tid >> (narrow ? 3u : 4u);
    const uint32_t row0 = wg * (rows_per_pass << 2) + r_loc;
    const uint32_t block0 = row0 * nb + g;

    auto run_fmt = [&](auto fmt_tag, const void* wq_p, const void* wh_p, const void* wd_p) {
        constexpr uint32_t F = decltype(fmt_tag)::value;
        const uint32_t q_rb = row_q_bytes<F>(a.ff);
        const uint32_t h_rb = row_h_bytes<F>(a.ff);
        const uint32_t d_rb = row_d_bytes<F>(a.ff);
        const Srd swq = make_srd(wq_p, kD * q_rb);
        const Srd swd = make_srd(wd_p, kD * d_rb);
        const Srd swh = h_rb ? make_srd(wh_p, kD * h_rb) : swd;
        const uint32_t pass_q = rows_per_pass * q_rb;
        const uint32_t pass_h = rows_per_pass * h_rb;
        const uint32_t pass_d = rows_per_pass * d_rb;

        auto load_pass = [&](uint32_t pass_idx, uint4& w0, uint4& w1, uint32_t& wh0, uint32_t& wh1, uint32_t& dm) {
            if (g < nb && (row0 + pass_idx * rows_per_pass) < kD) {
                if constexpr (F == kWFmtQ8) {
                    w0 = buf_ld<uint4, 3>(swq, block0 << 5, pass_idx * pass_q);
                    w1 = buf_ld<uint4, 3>(swq, (block0 << 5) + 16u, pass_idx * pass_q);
                    dm = buf_ld<uint16_t, 3>(swd, block0 << 1, pass_idx * pass_d);
                    wh0 = wh1 = 0u;
                } else if constexpr (F == kWFmtQ4) {
                    w0 = buf_ld<uint4, 3>(swq, block0 << 4, pass_idx * pass_q);
                    dm = buf_ld<uint16_t, 3>(swd, block0 << 1, pass_idx * pass_d);
                    wh0 = wh1 = 0u;
                } else if constexpr (F == kWFmtQ4K) {
                    w0 = buf_ld<uint4, 3>(swq, block0 << 4, pass_idx * pass_q);
                    dm = buf_ld<uint32_t, 3>(swd, block0 << 2, pass_idx * pass_d);
                    wh0 = wh1 = 0u;
                } else if constexpr (F == kWFmtQ5K) {
                    w0 = buf_ld<uint4, 3>(swq, block0 << 4, pass_idx * pass_q);
                    wh0 = buf_ld<uint32_t, 3>(swh, block0 << 2, pass_idx * pass_h);
                    dm = buf_ld<uint32_t, 3>(swd, block0 << 2, pass_idx * pass_d);
                    wh1 = 0u;
                } else {
                    w0 = buf_ld<uint4, 3>(swq, block0 << 4, pass_idx * pass_q);
                    const uint2 h2 = buf_ld<uint2, 3>(swh, block0 << 3, pass_idx * pass_h);
                    wh0 = h2.x; wh1 = h2.y;
                    dm = buf_ld<uint32_t, 3>(swd, block0 << 2, pass_idx * pass_d);
                }
            }
        };

        float* slot_out = VJ_GLOBAL_PTR(float, a.slot_out);
        if constexpr (Check) {
            uint4 w0{}, w1{}; uint32_t wh0 = 0, wh1 = 0, dm = 0;
            load_pass(0, w0, w1, wh0, wh1, dm);
            Q4_SCHED_BARRIER();
            if (token < cnt) {
                const uint32_t b = token*16u + (k>>5);
                quant32_halfwave(activation, reinterpret_cast<int8_t*>(s_hq)+token*512u+k,
                                 (k&31u) ? nullptr : s_hd+b, (k&31u) ? nullptr : s_hs+b);
            }
            __syncthreads();
#pragma unroll 1
            for (uint32_t t = 0; t < cnt; ++t) {
                const uint32_t b = t*16u+g;
                const float v = dot32_any<F>(w0,w1,wh0,wh1,dm,s_hq[b*2],s_hq[b*2+1],s_hd[b],s_hs[b]);
                const float y = vjred::sum8_dpp(g < nb ? v : 0.f);
                const uint32_t m = (m_pack >> (t*8u)) & 255u;
                const uint32_t slot = (s_pack >> (t*8u)) & 255u;
                if (!g) slot_out[(m*9u+slot)*kD+row0] = y;
            }
            return;
        }

        if constexpr (F == kWFmtQ8) {
#pragma unroll 1
            for (uint32_t p = 0u; p < 4u; ++p) {
                uint4 w0{}, w1{}; uint32_t wh0 = 0u, wh1 = 0u, dm = 0u;
                load_pass(p, w0, w1, wh0, wh1, dm);
                Q4_SCHED_BARRIER();
                const uint32_t row = row0 + p * rows_per_pass;
                if (row < kD) {
#pragma unroll 1
                    for (uint32_t t = 0u; t < cnt; ++t) {
                        float part = 0.0f;
                        if (g < nb) {
                            const uint4 x0 = s_hq[t * 32u + (g << 1)];
                            const uint4 x1 = s_hq[t * 32u + ((g << 1) | 1u)];
                            part = dot32_any<F>(w0, w1, wh0, wh1, dm, x0, x1, s_hd[t * 16u + g], s_hs[t * 16u + g]);
                        }
                        const float val = narrow ? vjred::sum8_dpp(part) : sum16_dpp(part);
                        if (g == 0u) {
                            const uint32_t mt = Q4_UNIFORM((m_pack >> (t << 3)) & 0xFFu);
                            const uint32_t slt = Q4_UNIFORM((s_pack >> (t << 3)) & 0xFFu);
                            slot_out[(uint64_t(mt) * 9u + slt) * kD + row] = val;
                        }
                    }
                }
            }
        } else {
            // Routed experts (Q4/Q5K/Q6K): issue 2 rows back-to-back per pair before first wait;
            // both rows use the same quantized activation and task metadata.
#pragma unroll 1
            for (uint32_t pair = 0u; pair < 2u; ++pair) {
                uint4 wa0{}, wa1{}, wb0{}, wb1{};
                uint32_t wha0 = 0u, wha1 = 0u, dma = 0u, whb0 = 0u, whb1 = 0u, dmb = 0u;
                load_pass(pair * 2u, wa0, wa1, wha0, wha1, dma);
                load_pass(pair * 2u + 1u, wb0, wb1, whb0, whb1, dmb);
                Q4_SCHED_BARRIER();
                const uint32_t ra = row0 + (pair * 2u) * rows_per_pass;
                // kD divides evenly into both 64- and 128-row groups.
                static_assert(kD % 128u == 0u);
                const uint32_t rb = ra + rows_per_pass;
                if (rb < kD) {
#pragma unroll 1
                    for (uint32_t t = 0u; t < cnt; ++t) {
                        float pa = 0.0f, pb = 0.0f;
                        if (g < nb) {
                            const uint4 x0 = s_hq[t * 32u + (g << 1)];
                            const uint4 x1 = s_hq[t * 32u + ((g << 1) | 1u)];
                            pa = dot32_any<F>(wa0, wa1, wha0, wha1, dma, x0, x1, s_hd[t * 16u + g], s_hs[t * 16u + g]);
                            Q4_SCHED_BARRIER();
                            pb = dot32_any<F>(wb0, wb1, whb0, whb1, dmb, x0, x1, s_hd[t * 16u + g], s_hs[t * 16u + g]);
                        }
                        const float va = narrow ? vjred::sum8_dpp(pa) : sum16_dpp(pa);
                        const float vb = narrow ? vjred::sum8_dpp(pb) : sum16_dpp(pb);
                        if (g == 0u) {
                            const uint32_t mt = Q4_UNIFORM((m_pack >> (t << 3)) & 0xFFu);
                            const uint32_t slt = Q4_UNIFORM((s_pack >> (t << 3)) & 0xFFu);
                            slot_out[(uint64_t(mt) * 9u + slt) * kD + ra] = va;
                            slot_out[(uint64_t(mt) * 9u + slt) * kD + rb] = vb;
                        }
                    }
                }
            }
        }
    };

    if (expert_id == 0xFFFFu) {
        run_fmt(FmtTag<ShFmt>{}, VJ_GLOBAL_PTR(const void, a.sh_wq), VJ_GLOBAL_PTR(const void, a.sh_wh), VJ_GLOBAL_PTR(const void, a.sh_wd));
    } else {
        const uint64_t e = expert_id;
        const uint64_t q_off = e * uint64_t(kD) * row_q_bytes<ExpFmt>(a.ff);
        const uint64_t h_off = e * uint64_t(kD) * row_h_bytes<ExpFmt>(a.ff);
        const uint64_t d_off = e * uint64_t(kD) * row_d_bytes<ExpFmt>(a.ff);
        run_fmt(FmtTag<ExpFmt>{},
                VJ_GLOBAL_PTR(const uint8_t, a.exp_wq) + q_off,
                VJ_GLOBAL_PTR(const uint8_t, a.exp_wh) + h_off,
                VJ_GLOBAL_PTR(const uint8_t, a.exp_wd) + d_off);
    }
}

// 4. Deterministic 9-slot reduction into out[M, 2048] (zero atomics!).
// Grid: (32, M), block: 64 threads (1 wave/WG -> 128 WGs at M=4 saturates all 60 CUs!).
// Hoists all 9 slot loads via SRD + 9 scalar weights before first wait; exact 0..8 FMA order!
extern "C" __global__ __launch_bounds__(64) void vj_q4_moe_reduce(const MoeReduceKA a) {
    const uint32_t j = blockIdx.x * 64u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (j >= kD || m >= a.M) return;

    const Srd s_in = make_srd(VJ_GLOBAL_PTR(const float, a.slot_out) + uint64_t(m) * 9u * kD, 9u * kD * 4u);
    const uint32_t voff = j << 2;
    const float v0 = buf_ld<float>(s_in, voff, 0u * kD * 4u);
    const float v1 = buf_ld<float>(s_in, voff, 1u * kD * 4u);
    const float v2 = buf_ld<float>(s_in, voff, 2u * kD * 4u);
    const float v3 = buf_ld<float>(s_in, voff, 3u * kD * 4u);
    const float v4 = buf_ld<float>(s_in, voff, 4u * kD * 4u);
    const float v5 = buf_ld<float>(s_in, voff, 5u * kD * 4u);
    const float v6 = buf_ld<float>(s_in, voff, 6u * kD * 4u);
    const float v7 = buf_ld<float>(s_in, voff, 7u * kD * 4u);
    const float v8 = buf_ld<float>(s_in, voff, 8u * kD * 4u);

    const float* w = VJ_GLOBAL_PTR(const float, a.top_w) + uint64_t(m) * kTopK;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    const float w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7];
    const float w8 = VJ_GLOBAL_PTR(const float, a.sh_gate)[m];
    Q4_SCHED_BARRIER();

    float sum = 0.0f;
    sum = fmaf(w0, v0, sum);
    sum = fmaf(w1, v1, sum);
    sum = fmaf(w2, v2, sum);
    sum = fmaf(w3, v3, sum);
    sum = fmaf(w4, v4, sum);
    sum = fmaf(w5, v5, sum);
    sum = fmaf(w6, v6, sum);
    sum = fmaf(w7, v7, sum);
    sum = fmaf(w8, v8, sum);
    VJ_GLOBAL_PTR(float, a.out)[uint64_t(m) * kD + j] = sum;
}

// Concrete entry points for all synth (Q4/Q8) and UD-Q4_K_XL (Q4K/Q5K/Q6K/Q8) combinations!
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_grp_q4_q8(const MoeGrpUpKA a) { moe_up_grp_impl<kWFmtQ4, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_grp_q4_q4(const MoeGrpUpKA a) { moe_up_grp_impl<kWFmtQ4, kWFmtQ4>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_grp_q4k_q8(const MoeGrpUpKA a) { moe_up_grp_impl<kWFmtQ4K, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_grp_q5k_q8(const MoeGrpUpKA a) { moe_up_grp_impl<kWFmtQ5K, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_grp_q5k_q5k(const MoeGrpUpKA a) { moe_up_grp_impl<kWFmtQ5K, kWFmtQ5K>(a); }

// Amortize the task fetch and activation staging over 16 output pairs.
extern "C" __global__ __launch_bounds__(1024) void vj_q4_up16_q4k(const MoeGrpUpKA a) { moe_up_grp_f32_impl<kWFmtQ4K, kWFmtQ8, true, 16>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_up16_q5k(const MoeGrpUpKA a) { moe_up_grp_f32_impl<kWFmtQ5K, kWFmtQ8, true, 16>(a); }
extern "C" __global__ __launch_bounds__(512) void vj_q4_prefill_up_q4k(const MoeGrpUpKA a) { moe_up_grp_f32_impl<kWFmtQ4K, kWFmtQ8, true, 8>(a); }
extern "C" __global__ __launch_bounds__(512) void vj_q4_prefill_up_q5k(const MoeGrpUpKA a) { moe_up_grp_f32_impl<kWFmtQ5K, kWFmtQ8, true, 8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_check_up_q4k(const MoeGrpUpKA a) { moe_up_grp_f32_impl<kWFmtQ4K, kWFmtQ8, true>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_check_up_q5k(const MoeGrpUpKA a) { moe_up_grp_f32_impl<kWFmtQ5K, kWFmtQ8, true>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_grp_f32_q4_q8(const MoeGrpUpKA a) { moe_up_grp_f32_impl<kWFmtQ4, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_grp_f32_q4k_q8(const MoeGrpUpKA a) { moe_up_grp_f32_impl<kWFmtQ4K, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_grp_f32_q5k_q8(const MoeGrpUpKA a) { moe_up_grp_f32_impl<kWFmtQ5K, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_grp_f32_q5k_q5k(const MoeGrpUpKA a) { moe_up_grp_f32_impl<kWFmtQ5K, kWFmtQ5K>(a); }

extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_dn_grp_q4_q8(const MoeGrpDownKA a) { moe_dn_grp_impl<kWFmtQ4, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_dn_grp_q4_q4(const MoeGrpDownKA a) { moe_dn_grp_impl<kWFmtQ4, kWFmtQ4>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_dn_grp_q5k_q8(const MoeGrpDownKA a) { moe_dn_grp_impl<kWFmtQ5K, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_dn_grp_q6k_q8(const MoeGrpDownKA a) { moe_dn_grp_impl<kWFmtQ6K, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_dn_grp_q5k_q5k(const MoeGrpDownKA a) { moe_dn_grp_impl<kWFmtQ5K, kWFmtQ5K>(a); }

extern "C" __global__ __launch_bounds__(1024) void vj_q4_dn_plan_q5k(const MoeGrpDownKA a) { moe_dn_grp_f32_impl<kWFmtQ5K, kWFmtQ8, true, true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_dn_plan_q6k(const MoeGrpDownKA a) { moe_dn_grp_f32_impl<kWFmtQ6K, kWFmtQ8, true, true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_check_dn_q5k(const MoeGrpDownKA a) { moe_dn_grp_f32_impl<kWFmtQ5K, kWFmtQ8, true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_check_dn_q6k(const MoeGrpDownKA a) { moe_dn_grp_f32_impl<kWFmtQ6K, kWFmtQ8, true>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_dn_grp_f32_q4_q8(const MoeGrpDownKA a) { moe_dn_grp_f32_impl<kWFmtQ4, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_dn_grp_f32_q5k_q8(const MoeGrpDownKA a) { moe_dn_grp_f32_impl<kWFmtQ5K, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_dn_grp_f32_q6k_q8(const MoeGrpDownKA a) { moe_dn_grp_f32_impl<kWFmtQ6K, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_dn_grp_f32_q5k_q5k(const MoeGrpDownKA a) { moe_dn_grp_f32_impl<kWFmtQ5K, kWFmtQ5K>(a); }
