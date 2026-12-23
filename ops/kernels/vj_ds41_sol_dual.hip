// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_SOL_DUAL
#define VJ_DS41_ATTN_CHAIN_ONLY
#define VJ_DS41_RMS_QUANT_FAST_ROW_ONLY
#include "ops/kernels/vj_ds41_trunk_gemv_b.hip"
#include "ops/kernels/vj_ds41_rms_quant_fast.hip"
#include "ops/kernels/vj_ds41_hc_pre_v2.hip"
#include "ops/kernels/vj_ds41_raw_sol.hpp"
#include "ops/kernels/vj_ds41_sol_dot.hiph"


namespace vjrmqfast {
// Same arithmetic as rms_quant_row_fast, with the inverse broadcast word
// supplied from the caller's shared union so no extra 4 B LDS allocation exists.
template <uint32_t Threads = kThreads>
VJ_RQF_DEV void rms_quant_row_fast_sh(const vjds41spec::RmsQuantArgs& a, float* sinv) {
    static_assert(Threads >= 64 && Threads % 64 == 0);
    const uint32_t cols = a.cols, mode = a.mode;
    if (cols == 0u || (cols & 31u) != 0u || mode > 2u) return;
    const RQCF x = reinterpret_cast<RQCF>(a.x);
    const RQCF w = reinterpret_cast<RQCF>(a.w);
    const RQF out = reinterpret_cast<RQF>(a.out);
    const RQI8 q = reinterpret_cast<RQI8>(a.q);
    const RQF sc = reinterpret_cast<RQF>(a.sc);
    const uint32_t tid = threadIdx.x;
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
struct PackedRow {
    uint4 lo[160], hi[160];
    float scale[160];
    int sum[160];
};
static_assert(sizeof(PackedRow) == 6400, "PackedRow is 6400 B");
struct MixState {
    float s_mix[vjhcv2::kMix];
    float s_pre[vjhcv2::kHc];
    float s_post[vjhcv2::kHc];
    float s_comb[vjhcv2::kHc * vjhcv2::kHc];
    float s_inv[1];
    uint32_t s_won;
};
union alignas(16) Shared {
    float4 raw[512];   // 8192 B exchange / tail helpers
    PackedRow pack;    // 6400 B projection activation
    MixState mix;      // 200 B mix epilogue
};
static_assert(sizeof(Shared) == 8192, "Shared union must be 8 KiB");

// Collapse reads H once. Each thread keeps its 2 or 3 float4 values in
// registers; the upper 256 threads exchange both odd stripes through the
// first 8 KiB shared scratch. Exact legacy 5-term FMA order and ordered8 sum.
__device__ __forceinline__ void collapse(const vjhcv2::VjDs41HcPreV2Args& h, bool publish, Shared& sh) {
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
    float4* odd = sh.raw;
    const float4 first = load_y(t);
    const float4 second = load_y(t + 512);
    float4 third{};
    if (t >= 256) {
        odd[t - 256] = first;
        odd[t] = second;
    } else {
        third = load_y(t + 1024);
    }
    __syncthreads();
    float rpart = 0.f;
    if (t < 256) {
        float4 ss{};
#pragma unroll
        for (unsigned k = 0; k < 5; ++k) {
            const float4 z = k == 0 ? first : k == 1 ? odd[t] : k == 2 ? second : k == 3 ? odd[t + 256] : third;
            ss.x = fmaf(z.x, z.x, ss.x);
            ss.y = fmaf(z.y, z.y, ss.y);
            ss.z = fmaf(z.z, z.z, ss.z);
            ss.w = fmaf(z.w, z.w, ss.w);
        }
        rpart = warp32_sum((ss.x + ss.y) + (ss.z + ss.w));
    }
    __syncthreads();
    float* part = reinterpret_cast<float*>(&odd[400]);
    if (t < 256 && !(t & 31)) part[t >> 5] = rpart;
    __syncthreads();
    float total = part[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) total += part[w];
    const float invv = 1.f / sqrtf(total / 5120.f + h.norm_eps);
    auto& lo = sh.pack.lo;
    auto& hi = sh.pack.hi;
#pragma unroll 1
    for (unsigned i = 0; i < 3; ++i) {
        const unsigned j = t + i * vjsol::kDualThreads;
        if (j >= 1280) break;
        const bool has_w = h.norm_w != 0;
        const float4 g = has_w ? ld_f4<false>(vjgc<float>(h.norm_w) + 4 * j) : float4{};
        float4 z = i == 0 ? first : i == 1 ? second : third;
        if (has_w) {
            z.x = (z.x * invv) * g.x;
            z.y = (z.y * invv) * g.y;
            z.z = (z.z * invv) * g.z;
            z.w = (z.w * invv) * g.w;
        }
        float m = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
        for (int k = 1; k <= 4; k *= 2) m = fmaxf(m, __shfl_xor(m, k, 32));
        const auto code = [&](float v) { return unsigned(uint8_t(q8_code(v, m))); };
        const unsigned u = code(z.x) | (code(z.y) << 8) | (code(z.z) << 16) | (code(z.w) << 24);
        const unsigned mate = __shfl_xor(u, 1, 32);
        const unsigned packed = (j & 1) ? tb_perm_b32(u, mate, 0x07050301u)
                                        : tb_perm_b32(mate, u, 0x06040200u);
        reinterpret_cast<unsigned*>((j & 4) ? hi : lo)[(j / 8) * 4 + (j & 3)] = packed;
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

// Two mix rows per WG: all 512 threads active, 12 WGs total. Each 256-thread
// row keeps the exact legacy per-logical-thread FMA chains and ordered8 sum.
__device__ __forceinline__ void dual_mix(const vjhcv2::VjDs41HcPreV2Args& a, MixState& s) {
    using namespace vjhcv2;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint32_t dim = a.dim, hcdim = 4u * dim;
    if (a.n == 0u || dim == 0u || dim > kMaxDim || (dim & 31u) != 0u || hcdim == 0u || a.scratch == 0ull) {
        if (tid == 0u && a.status) atomicOr(vjg<uint32_t>(a.status), 1u);
        return;
    }
    const uint32_t wg = blockIdx.x;
    constexpr unsigned kMixWGs = kMixBlocks / 2u;  // 24 rows / 2 rows per WG = 12
    constexpr unsigned arrivals = kMixWGs;
    if (wg < arrivals) {
        const uint32_t row = wg * 2u + (tid >> 8);
        const uint32_t logical = tid & 255u;
        const uint64_t row_off = mul_bits6(row, hcdim);
        const VJGC<float> xp = vjgc<float>(a.x);
        const VJGC<float> wp = vjgc<float>(a.hc_fn) + row_off;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        struct Pair { float4 x, w; };
        const auto load = [&](unsigned stripe) {
            unsigned off = (logical + stripe * kThreads) * 4;
            return Pair{ld_f4<false>(xp + off), ld_f4<true>(wp + off)};
        };
        const auto step = [&](Pair p) {
            const float4 xf = p.x, wf = p.w;
            a0 = fmaf(xf.x, wf.x, a0); a1 = fmaf(xf.y, wf.y, a1);
            a2 = fmaf(xf.z, wf.z, a2); a3 = fmaf(xf.w, wf.w, a3);
            if (row == 0u) {
                q0 = fmaf(xf.x, xf.x, q0); q1 = fmaf(xf.y, xf.y, q1);
                q2 = fmaf(xf.z, xf.z, q2); q3 = fmaf(xf.w, xf.w, q3);
            }
        };
#pragma unroll 1
        for (unsigned i = 0; i < 18; i += 3) {
            const Pair p = load(i), q = load(i + 1), r = load(i + 2);
            step(p); step(q); step(r);
        }
        {
            const Pair p = load(18), q = load(19);
            step(p); step(q);
        }
        const float dot = warp32_sum((a0 + a1) + (a2 + a3));
        float x2v = 0.0f;
        if (row == 0u) x2v = warp32_sum((q0 + q1) + (q2 + q3));
        if (lane == 0u) {
            *vjg<float>(a.scratch + kDotOff + (row * kWarps + (logical >> 5)) * sizeof(float)) = dot;
            if (row == 0u)
                *vjg<float>(a.scratch + kX2Off + (logical >> 5) * sizeof(float)) = x2v;
        }
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            __threadfence();
            const uint32_t old = atomicAdd(vjg<uint32_t>(a.scratch + kMixCntOff), 1u);
            s.s_won = (old == arrivals - 1u) ? 1u : 0u;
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
        return;
    }
}

// row < 1280. Keep address arithmetic in the 24-bit multiplier.
VJ_TB_DEV unsigned dual_block(unsigned row, unsigned lane) {
    unsigned base;
    asm("v_mul_u32_u24 %0, 0xa0, %1" : "=v"(base) : "v"(row));
    return base + lane;
}


__device__ __forceinline__ void tb_acc_pair(TrunkBlock p, TrunkBlock q, const uint4* xlo, const uint4* xhi,
                                             const float* xs, const int32_t* s8, uint32_t b, float& ap, float& aq) {
    const uint4 lo = xlo[b], hi = xhi[b];
    const int32_t sm = s8[b];
    const float sc = xs[b];
    const int32_t d0 = tb_w4_xor_dot_corr(p.lo, lo, hi, sm);
    ap = fmaf(static_cast<float>(d0), tb_f16(p.scale) * sc, ap);
    const int32_t d1 = tb_w4_xor_dot_corr(q.lo, lo, hi, sm);
    aq = fmaf(static_cast<float>(d1), tb_f16(q.scale) * sc, aq);
}

#ifdef VJ_SOL_DUAL_CHAIN
VJ_TB_DEV void sol_dual_produce(const DualQkvRmsArgs& a) {
#else
extern "C" __global__ __launch_bounds__(512, 6) void vj_ds41_sol_dual(DualQkvRmsArgs a) {
    const vjsol::Drain drain;
#endif
    const auto& g = a.gemv;
    using Descriptor = const vjhcv2::VjDs41HcPreV2Args __attribute__((address_space(4)));
    vjhcv2::VjDs41HcPreV2Args h;
    __builtin_memcpy(&h, reinterpret_cast<Descriptor*>(g.reserved), sizeof h);
    const unsigned wg = blockIdx.x, t = threadIdx.x;
    __shared__ Shared sh;
    if (wg < (vjhcv2::kMixBlocks / 2u)) {
        dual_mix(h, sh.mix);
        return;
    }
    if (wg < vjsol::kMix) return;  // mix packed into 12 WGs
    const unsigned group = wg - vjsol::kMix;
    const bool kv = group >= g.grid_a;
    collapse(h, group == 0, sh);
    const auto& x = sh.pack;
    const auto w = tb_make_srd(kv ? g.w_b : g.w_a), ws = tb_make_srd(kv ? g.ws_b : g.ws_a);
    const unsigned row = vjsol::dual_row(kv ? group - g.grid_a : group, t, 0);
    const unsigned lane = t & 31, base = dual_block(row, lane);
    float a0 = 0.f, a1 = 0.f;
    const auto fetch = [&](unsigned b) { return tb_fetch<kW4A8>(w, ws, base * 16, base * 2, b); };
    auto p = fetch(0), q = fetch(16 * 160);
#pragma unroll 1
    for (unsigned k = 0; k < 128; k += 32) {
        auto pn = fetch(k + 32);
        auto qn = fetch(k + 32 + 16 * 160);
        tb_acc_pair(p, q, x.lo, x.hi, x.scale, x.sum, lane + k, a0, a1);
        p = pn; q = qn;
    }
    tb_acc_pair(p, q, x.lo, x.hi, x.scale, x.sum, lane + 128, a0, a1);
    a0 = tb_half_sum(a0);
    a1 = tb_half_sum(a1);
    if (!lane) {
        tb_store_f32(kv ? g.y_b : g.y_a, row, a0);
        tb_store_f32(kv ? g.y_b : g.y_a, row + 16, a1);
    }
    __threadfence();
    __syncthreads();
    unsigned& last = *reinterpret_cast<unsigned*>(&sh.raw[400]);
    auto counter = vjg<unsigned>(a.counters + kv * kDualRmsCounterStride);
    if (!t)
        last = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1 ==
               (kv ? g.grid_b : g.grid_a);
    __syncthreads();
    if (!last) return;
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
    vjrmqfast::rms_quant_row_fast_sh<vjsol::kDualThreads>(r, reinterpret_cast<float*>(&sh.raw[401]));
    if (!t) __hip_atomic_store(counter, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
} // namespace vjds41trunk_b
