// SPDX-License-Identifier: AGPL-3.0-only
// Latency-first SOL dual kernel (opt-in via VJ_DS41_SOL_DUAL_V2=1). Grid = 52 WGs x 1024 threads:
//   0..23  one mix row each: 4 groups of 256 threads fetch 4 stripes each in one batch, then hand the
//          ordered FMA chain on through LDS, so 20 dependent round trips become one.
//   24..43 wq_a, 44..51 wkv: 64 rows per WG, so the shared collapse runs 28 times instead of 56.
// Arithmetic order is that of vj_ds41_sol_dual.
#define VJ_SOL_DUAL
#define VJ_DS41_ATTN_CHAIN_ONLY
#define VJ_DS41_RMS_QUANT_FAST_ROW_ONLY
#include "ops/kernels/vj_ds41_trunk_gemv_b.hip"
#include "ops/kernels/vj_ds41_rms_quant_fast.hip"
#include "ops/kernels/vj_ds41_hc_pre_v2.hip"
#include "ops/kernels/vj_ds41_raw_sol.hpp"
#include "ops/kernels/vj_ds41_sol_dot.hiph"

namespace vjrmqfast {
template <uint32_t Threads = kThreads>
VJ_RQF_DEV void rms_quant_row_fast_sh_v2(const vjds41spec::RmsQuantArgs& a, float* sinv) {
    static_assert(Threads >= 64 && Threads % 64 == 0);
    const uint32_t cols = a.cols, mode = a.mode;
    if (cols == 0u || (cols & 31u) != 0u || mode > 2u) return;
    const RQCF x = reinterpret_cast<RQCF>(a.x);
    const RQCF w = reinterpret_cast<RQCF>(a.w);
    const RQF out = reinterpret_cast<RQF>(a.out);
    const RQI8 q = reinterpret_cast<RQI8>(a.q);
    const RQF sc = reinterpret_cast<RQF>(a.sc);
    uint32_t tid = threadIdx.x;
    asm volatile("" : "+v"(tid));
    if (tid < 64u) {
        const uint32_t lane = tid;
        float ss = 0.0f;
        uint32_t c = lane;
        for (; c + 192u < cols; c += 256u) {
            const float v0 = x[c], v1 = x[c + 64u], v2 = x[c + 128u], v3 = x[c + 192u];
            ss = fmaf(v0, v0, ss); ss = fmaf(v1, v1, ss);
            ss = fmaf(v2, v2, ss); ss = fmaf(v3, v3, ss);
        }
        for (; c < cols; c += 64u) ss = fmaf(x[c], x[c], ss);
        ss += __shfl_xor(ss, 32, 64);
        ss += __shfl_xor(ss, 16, 64);
        ss += __shfl_xor(ss, 8, 64);
        ss += __shfl_xor(ss, 4, 64);
        ss += __shfl_xor(ss, 2, 64);
        ss += __shfl_xor(ss, 1, 64);
        if (tid == 0u) sinv[0] = rsqrtf(ss / static_cast<float>(cols) + a.eps);
    }
    __syncthreads();
    const float inv = sinv[0];
    const uint32_t grp = tid >> 3;
    const uint32_t j = tid & 7u;
    const uint32_t nb = cols >> 5;
    for (uint32_t b = grp; b < nb; b += Threads / 8u) {
        const uint32_t c = (b << 5) + (j << 2);
        const float4 xv = ld_f4<true>(x + c);
        const float4 wv = ld_f4<false>(w + c);
        float4 v;
        v.x = (xv.x * inv) * wv.x;
        v.y = (xv.y * inv) * wv.y;
        v.z = (xv.z * inv) * wv.z;
        v.w = (xv.w * inv) * wv.w;
        if (out) st_f4(out + c, v);
        if (mode == 2u) continue;
        float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        mx = fmaxf(mx, __shfl_xor(mx, 1, 32));
        mx = fmaxf(mx, __shfl_xor(mx, 2, 32));
        mx = fmaxf(mx, __shfl_xor(mx, 4, 32));
        if (mode == 1u) {
            const float d = mx * (1.0f / 127.0f);
            const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
            int32_t c0 = __float2int_rn(v.x * id), c1 = __float2int_rn(v.y * id);
            int32_t c2 = __float2int_rn(v.z * id), c3 = __float2int_rn(v.w * id);
            c0 = c0 > 127 ? 127 : (c0 < -127 ? -127 : c0);
            c1 = c1 > 127 ? 127 : (c1 < -127 ? -127 : c1);
            c2 = c2 > 127 ? 127 : (c2 < -127 ? -127 : c2);
            c3 = c3 > 127 ? 127 : (c3 < -127 ? -127 : c3);
            const uint32_t pack = static_cast<uint32_t>(static_cast<uint8_t>(c0)) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16) |
                                  (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24);
            *reinterpret_cast<RQU32>(reinterpret_cast<uint64_t>(q + c)) = pack;
            if (j == 0u && sc) sc[b] = d;
        } else {
            const float d = mx * (1.0f / 7.0f);
            const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
            int32_t c0 = __float2int_rn(v.x * id), c1 = __float2int_rn(v.y * id);
            int32_t c2 = __float2int_rn(v.z * id), c3 = __float2int_rn(v.w * id);
            c0 = c0 > 7 ? 7 : (c0 < -8 ? -8 : c0);
            c1 = c1 > 7 ? 7 : (c1 < -8 ? -8 : c1);
            c2 = c2 > 7 ? 7 : (c2 < -8 ? -8 : c2);
            c3 = c3 > 7 ? 7 : (c3 < -8 ? -8 : c3);
            const uint32_t byte0 = (static_cast<uint32_t>(c0) & 0xFu) | ((static_cast<uint32_t>(c1) & 0xFu) << 4);
            const uint32_t byte1 = (static_cast<uint32_t>(c2) & 0xFu) | ((static_cast<uint32_t>(c3) & 0xFu) << 4);
            *reinterpret_cast<RQU16>(reinterpret_cast<uint64_t>(q + (b << 4) + (j << 1))) =
                static_cast<uint16_t>(byte0 | (byte1 << 8));
            int32_t sum = c0 + c1 + c2 + c3;
            sum += __shfl_xor(sum, 1, 32);
            sum += __shfl_xor(sum, 2, 32);
            sum += __shfl_xor(sum, 4, 32);
            if (j == 0u && sc) {
                sc[2u * b] = d;
                sc[2u * b + 1u] = d * static_cast<float>(sum);
            }
        }
    }
}
}  // namespace vjrmqfast

namespace vjds41trunk_b {
namespace {
constexpr unsigned kDualV2Threads = 1024u;
constexpr unsigned kDualV2Rows = 64u;
constexpr unsigned kDualV2MixWGs = 24u;  // 1 row per WG
constexpr unsigned kDualV2Grid = kDualV2MixWGs + (1280u + 512u) / kDualV2Rows;  // 24 + 20 + 8 = 52

struct PackedRowV2 {
    uint4 lo[160], hi[160];
    float scale[160];
    int sum[160];
};
struct MixStateV2 {
    float s_mix[vjhcv2::kMix];
    float s_pre[vjhcv2::kHc];
    float s_post[vjhcv2::kHc];
    float s_comb[vjhcv2::kHc * vjhcv2::kHc];
    float s_inv[1];
    uint32_t s_won;
};
struct SharedV2 {
    union {
        PackedRowV2 pack;
        MixStateV2 mix;
        float4 odd[768];
        float4 chain[256][2];
    };
    float part[8];
    float sinv[1];
    uint32_t last;
};

// 1024 threads: H is read once, one batch. Exact legacy 5-term FMA order (k = 0..4 for t + k*256) and ordered8 sum.
__device__ __forceinline__ void collapse_1024(const vjhcv2::VjDs41HcPreV2Args& h, bool publish, SharedV2& sh) {
    using namespace vjhcv2;
    const unsigned t = threadIdx.x;
    const auto p = ld_f4<false>(vjgc<float>(h.pre_in));
    const VJGC<float> xp = vjgc<float>(h.x);
    const auto mix = [&](float x, float u, float v, float w) {
        return vjhcboundaryv3::collapse(p.x, p.y, p.z, p.w, x, u, v, w);
    };
    const auto load_y = [&](unsigned j) {
        const auto src = xp + 4 * j;
        const auto a = ld_f4<false>(src), b = ld_f4<false>(src + 5120);
        const auto c = ld_f4<false>(src + 10240), d = ld_f4<false>(src + 15360);
        return float4{mix(a.x, b.x, c.x, d.x), mix(a.y, b.y, c.y, d.y),
                      mix(a.z, b.z, c.z, d.z), mix(a.w, b.w, c.w, d.w)};
    };
    const float4 y0 = load_y(t);
    float4 y1{};
    if (t < 256u) y1 = load_y(t + 1024u);
    else sh.odd[t - 256u] = y0;
    __syncthreads();
    float rpart = 0.f;
    if (t < 256u) {
        float4 ss{};
#pragma unroll
        for (unsigned k = 0; k < 5; ++k) {
            const float4 z = k == 0 ? y0 : k == 4 ? y1 : sh.odd[t + (k - 1) * 256u];
            ss.x = fmaf(z.x, z.x, ss.x);
            ss.y = fmaf(z.y, z.y, ss.y);
            ss.z = fmaf(z.z, z.z, ss.z);
            ss.w = fmaf(z.w, z.w, ss.w);
        }
        rpart = warp32_sum((ss.x + ss.y) + (ss.z + ss.w));
        if (!(t & 31u)) sh.part[t >> 5] = rpart;
    }
    __syncthreads();
    float total = sh.part[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) total += sh.part[w];
    const float invv = 1.f / sqrtf(total / 5120.f + h.norm_eps);
    const bool has_w = h.norm_w != 0;
#pragma unroll 1
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned j = t + i * 1024u;
        if (j >= 1280u) break;
        const float4 g = has_w ? ld_f4<false>(vjgc<float>(h.norm_w) + 4 * j) : float4{};
        float4 z = i ? y1 : y0;
        if (has_w) {
            z.x = (z.x * invv) * g.x;
            z.y = (z.y * invv) * g.y;
            z.z = (z.z * invv) * g.z;
            z.w = (z.w * invv) * g.w;
        }
        float m = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
        for (int s = 1; s <= 4; s *= 2) m = fmaxf(m, __shfl_xor(m, s, 32));
        const auto code = [&](float v) { return unsigned(uint8_t(q8_code(v, m))); };
        const unsigned u = code(z.x) | (code(z.y) << 8) | (code(z.z) << 16) | (code(z.w) << 24);
        const unsigned mate = __shfl_xor(u, 1, 32);
        const unsigned packed = (j & 1) ? tb_perm_b32(u, mate, 0x07050301u)
                                        : tb_perm_b32(mate, u, 0x06040200u);
        reinterpret_cast<unsigned*>(sh.pack.lo)[((j & 4u) ? 640u : 0u) + (j >> 3) * 4u + (j & 3u)] = packed;
        int sm = tb_dot4(0x01010101u, mate, tb_dot4(0x01010101u, u, 0));
        sm += __shfl_xor(sm, 2, 32);
        sm += __shfl_xor(sm, 4, 32);
        if (publish) vjg<unsigned>(h.yq8)[j] = u;
        if (!(j & 7)) {
            const float sc = h.norm_w ? q8_scale(m) : q8_scale(m) * invv;
            sh.pack.sum[j / 8] = 8 * sm;
            sh.pack.scale[j / 8] = sc;
            if (publish) vjg<float>(h.yq8s)[j / 8] = sc;
        }
    }
    __syncthreads();
}

// One mix row per WG, 24 WGs.
// Exact legacy per-logical-thread FMA chains and ordered8 sum.
__device__ __forceinline__ void dual_mix_1024(const vjhcv2::VjDs41HcPreV2Args& a, SharedV2& sh) {
    using namespace vjhcv2;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint32_t dim = a.dim, hcdim = 4u * dim;
    if (a.n == 0u || dim == 0u || dim > kMaxDim || (dim & 31u) != 0u || hcdim == 0u || a.scratch == 0ull) {
        if (tid == 0u && a.status) atomicOr(vjg<uint32_t>(a.status), 1u);
        return;
    }
    const uint32_t row = blockIdx.x;
    const uint64_t row_off = mul_bits6(row, hcdim);
    MixStateV2& s = sh.mix;
    const uint32_t logical = tid & 255u, grp = __builtin_amdgcn_readfirstlane(tid >> 8);
    float4 xf[4], wf[4];
    const auto xs = tb_make_srd(a.x), ws = tb_make_srd(a.hc_fn + row_off * 4u);
    const unsigned vo = logical * 16u;
    const auto issue = [&](unsigned first) {
#pragma unroll
        for (unsigned k = 0; k < 4u; ++k) {
            const unsigned so = (first + k) * kThreads * 16u;  // scalar offset: no address registers
            xf[k] = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(xs, vo, so, 0));
            wf[k] = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(ws, vo, so, 3));
        }
    };
    // Stripes 0-15 in one batch over the four groups; group 0 requests 16-19 right after its turn.
    issue(grp * 4u);
#pragma unroll 1
    for (unsigned turn = 0; turn < 5u; ++turn) {
        if (grp == (turn & 3u)) {
            float4 c = turn ? sh.chain[logical][0] : float4{};
#pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                c.x = fmaf(xf[k].x, wf[k].x, c.x); c.y = fmaf(xf[k].y, wf[k].y, c.y);
                c.z = fmaf(xf[k].z, wf[k].z, c.z); c.w = fmaf(xf[k].w, wf[k].w, c.w);
            }
            sh.chain[logical][0] = c;
            float4 q{};
            if (row == 0u) {
                if (turn) q = sh.chain[logical][1];
#pragma unroll
                for (unsigned k = 0; k < 4u; ++k) {
                    q.x = fmaf(xf[k].x, xf[k].x, q.x); q.y = fmaf(xf[k].y, xf[k].y, q.y);
                    q.z = fmaf(xf[k].z, xf[k].z, q.z); q.w = fmaf(xf[k].w, xf[k].w, q.w);
                }
            }
            if (row == 0u) sh.chain[logical][1] = q;
            if (turn == 0u) issue(16u);
            if (turn == 4u) {
                const float dot = warp32_sum((c.x + c.y) + (c.z + c.w));
                const float x2v = row == 0u ? warp32_sum((q.x + q.y) + (q.z + q.w)) : 0.0f;
                uint32_t lg = tid;
                asm volatile("" : "+v"(lg));  // keep the address out of the batch's live range
                if ((lg & 31u) == 0u) {
                    const uint32_t wv = (lg >> 5) & 7u;
                    *vjg<float>(a.scratch + kDotOff + (row * kWarps + wv) * sizeof(float)) = dot;
                    if (row == 0u) *vjg<float>(a.scratch + kX2Off + wv * sizeof(float)) = x2v;
                }
            }
        }
        __syncthreads();
    }
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        const uint32_t old = atomicAdd(vjg<uint32_t>(a.scratch + kMixCntOff), 1u);
        s.s_won = (old == kDualV2MixWGs - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (!s.s_won) return;
    __threadfence();
    float raw = 0.0f;
    if (tid <= kMix) {
        const VJGC<float> parts = tid == kMix
            ? vjgc<float>(a.scratch + kX2Off)
            : vjgc<float>(a.scratch + kDotOff) + tid * kWarps;
        raw = ld_f32<true>(parts);
        for (uint32_t i = 1u; i < kWarps; ++i) raw += ld_f32<true>(parts + i);
        if (tid == kMix) s.s_inv[0] = 1.0f / sqrtf(raw / static_cast<float>(hcdim) + a.norm_eps);
    }
    __syncthreads();
    if (tid < kMix) s.s_mix[tid] = raw * s.s_inv[0];
    __syncthreads();
    if (wave == 0u) {
        const float* scale = vjgc<float>(a.hc_scale);
        const float* base = vjgc<float>(a.hc_base);
        const uint32_t idx = lane & 15u, rr = idx >> 2, col = idx & 3u;
        if (lane < 8u) {
            const float v = vj_ds41::sigmoidf(s.s_mix[lane] * scale[lane >> 2] + base[lane]);
            if (lane < 4u) s.s_pre[lane] = v + a.hc_eps;
            else s.s_post[lane - 4u] = 2.0f * v;
        }
        float c = s.s_mix[8u + idx] * scale[2] + base[8u + idx];
        float m = __shfl(c, static_cast<int>(rr * 4u), 32);
        for (uint32_t k = 1u; k < 4u; ++k) {
            const float v = __shfl(c, static_cast<int>(rr * 4u + k), 32);
            m = v > m ? v : m;
        }
        const float e = expf(c - m);
        float ssum = __shfl(e, static_cast<int>(rr * 4u), 32);
        ssum += __shfl(e, static_cast<int>(rr * 4u + 1u), 32);
        ssum += __shfl(e, static_cast<int>(rr * 4u + 2u), 32);
        ssum += __shfl(e, static_cast<int>(rr * 4u + 3u), 32);
        c = e / ssum + a.hc_eps;
        for (uint32_t it = 0u; it < a.iters; ++it) {
            if (it) {
                float sr = __shfl(c, static_cast<int>(rr * 4u), 32);
                sr += __shfl(c, static_cast<int>(rr * 4u + 1u), 32);
                sr += __shfl(c, static_cast<int>(rr * 4u + 2u), 32);
                sr += __shfl(c, static_cast<int>(rr * 4u + 3u), 32);
                c = c / (sr + a.hc_eps);
            }
            float sc = __shfl(c, static_cast<int>(col), 32);
            sc += __shfl(c, static_cast<int>(4u + col), 32);
            sc += __shfl(c, static_cast<int>(8u + col), 32);
            sc += __shfl(c, static_cast<int>(12u + col), 32);
            c = c / (sc + a.hc_eps);
        }
        if (lane < 16u) s.s_comb[idx] = c;
    }
    __syncthreads();
    if (tid < kHc) {
        vjg<float>(a.pre)[tid] = s.s_pre[tid];
        vjg<float>(a.post)[tid] = s.s_post[tid];
    }
    if (tid < 16u) vjg<float>(a.comb)[tid] = s.s_comb[tid];
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        __hip_atomic_store(vjg<uint32_t>(a.scratch + kMixCntOff), 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}
}  // namespace

extern "C" __global__ __launch_bounds__(1024, 1) __attribute__((amdgpu_num_vgpr(48))) void vj_ds41_sol_dual_v2(DualQkvRmsArgs a) {
    const vjsol::Drain drain;
    const auto& g = a.gemv;
    using Descriptor = const vjhcv2::VjDs41HcPreV2Args __attribute__((address_space(4)));
    vjhcv2::VjDs41HcPreV2Args h;
    __builtin_memcpy(&h, reinterpret_cast<Descriptor*>(g.reserved), sizeof h);
    const unsigned wg = blockIdx.x, t = threadIdx.x;
    if (gridDim.x != kDualV2Grid || g.grid_a != 20u || g.grid_b != 8u || g.rows_a != 1280u || g.rows_b != 512u) {
        if (t == 0u && h.status) atomicOr(vjg<uint32_t>(h.status), 1u);
        return;
    }
    __shared__ SharedV2 sh;
    if (wg < kDualV2MixWGs) {
        dual_mix_1024(h, sh);
        return;
    }
    const unsigned group = wg - kDualV2MixWGs;
    const bool kv = group >= g.grid_a;
    collapse_1024(h, group == 0u, sh);
    const auto& x = sh.pack;
    const auto w = tb_make_srd(kv ? g.w_b : g.w_a), ws = tb_make_srd(kv ? g.ws_b : g.ws_a);
    const unsigned local_g = kv ? group - g.grid_a : group;
    const unsigned row = local_g * kDualV2Rows + (t >> 5);
    const unsigned lane = t & 31u;
    unsigned base;
    asm("v_mul_u32_u24 %0, 0xa0, %1" : "=v"(base) : "v"(row));
    base += lane;
    float a0 = 0.f, a1 = 0.f;
    const auto fetch = [&](unsigned b) { return tb_fetch<kW4A8>(w, ws, base * 16u, base * 2u, b); };
    const auto acc_pair = [&](TrunkBlock p, TrunkBlock q, uint32_t b) {
        const uint4 lo = x.lo[b], hi = x.hi[b];
        const int32_t sm = x.sum[b];
        const float sc = x.scale[b];
        const int32_t d0 = tb_w4_xor_dot_corr(p.lo, lo, hi, sm);
        a0 = fmaf(static_cast<float>(d0), tb_f16(p.scale) * sc, a0);
        const int32_t d1 = tb_w4_xor_dot_corr(q.lo, lo, hi, sm);
        a1 = fmaf(static_cast<float>(d1), tb_f16(q.scale) * sc, a1);
    };
    auto p = fetch(0u), q = fetch(32u * 160u);
#pragma unroll 1
    for (unsigned k = 0u; k < 128u; k += 32u) {
        auto pn = fetch(k + 32u);
        auto qn = fetch(k + 32u + 32u * 160u);
        acc_pair(p, q, lane + k);
        p = pn; q = qn;
    }
    acc_pair(p, q, lane + 128u);
    a0 = tb_half_sum(a0);
    a1 = tb_half_sum(a1);
    if (!lane) {
        tb_store_f32(kv ? g.y_b : g.y_a, row, a0);
        tb_store_f32(kv ? g.y_b : g.y_a, row + 32u, a1);
    }
    __threadfence();
    __syncthreads();
    auto counter = vjg<unsigned>(a.counters + kv * kDualRmsCounterStride);
    if (!t)
        sh.last = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u ==
                  (kv ? g.grid_b : g.grid_a);
    __syncthreads();
    if (!sh.last) return;
    __threadfence();
    vjds41spec::RmsQuantArgs r{};
    r.x = kv ? g.y_b : g.y_a;
    r.w = kv ? a.kv_gamma : a.q_gamma;
    r.out = kv ? a.kvn : a.qn;
    r.q = kv ? 0 : a.qq;
    r.sc = kv ? 0 : a.qs;
    r.eps = a.eps;
    r.cols = kv ? g.rows_b : g.rows_a;
    r.mode = kv ? 2 : a.q_mode;
    vjrmqfast::rms_quant_row_fast_sh_v2<kDualV2Threads>(r, sh.sinv);
    if (!t) __hip_atomic_store(counter, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
}  // namespace vjds41trunk_b
