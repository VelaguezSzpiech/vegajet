// SPDX-License-Identifier: AGPL-3.0-only
// Opus AC: Hy4-Flash MLA (+ every dense GEMV of the layer) for M = 1..8 tokens per launch, weights read once.
//
//   vj_hy4b_gemv        1024 x (<= 60) WGs. Up to 6 GEMV jobs; a row is decoded once and dotted with all M tokens.
//   vj_hy4b_absorb_kv   MlaAbsorb (attn_k_b read once for M) + per-token kv_a_norm / rope(k_pe) / latent store.
//   vj_hy4b_attend      (head, token) WGs: vj_hy4_mla_straight attend() over [0, pos0 + m], q rope fused.
//   vj_hy4b_value_gate  attn_v_b read once for M, x sigmoid(attn_gate), Q8 for attn_output.
//
// Per token, every output is computed with the M = 1 kernel's own operation order (copied leaf by leaf from
// vj_hy4_mla_straight.hip of opus-y, vj_hy4_straight.hip / vj_hy4_post_straight.hip of opus-r), so the batch is
// bit-identical to serial decode on the same inputs. Offline only: compiled and gated, never run on a GPU.
#include "vj_hy4_batch_dev.hiph"

using namespace vjb;
using vegajet::vm::LatentDesc;

namespace {

// ================================================================================================================
// vj_hy4b_gemv
// ================================================================================================================
// LDS: codes [M][5632 B] (as uint4 [M][352]) | scales [M][176] | zero terms [M][176] | block-sum parts [4][4]
// The router path reuses the code area as f32 chunks [M][1024].
constexpr uint32_t kQStride = kGemvMaxCols / 16u;  // uint4 per token
constexpr uint32_t kSStride = kGemvMaxCols / 32u;  // floats per token
__shared__ uint4 s_q[kMaxM * kQStride];
__shared__ float s_s[kMaxM * kSStride];
__shared__ int s_z[kMaxM * kSStride];
__shared__ float s_part[4][4];

DEV int8_t* s_bytes(uint32_t m) { return reinterpret_cast<int8_t*>(s_q + m * kQStride); }

// Stage the job's activation for all M tokens (every thread of the WG takes part; ends with a barrier).
DEV void stage_q8(const GemvJob& j, uint32_t M, uint32_t t) {
    const uint32_t n16 = j.cols / 16u, nb = j.cols / 32u;
#pragma unroll
    for (uint32_t m = 0; m < kMaxM; ++m) {
        if (m < M) {
            if (t < n16) s_q[m * kQStride + t] = Input(j.xa + uint64_t(m) * j.xa_st).vec(t);
            if (t < nb) s_s[m * kSStride + t] = Input(j.xb + uint64_t(m) * j.xb_st).f(t);
        }
    }
}
DEV void stage_quant(const GemvJob& j, uint32_t M, uint32_t t) {  // QuantizeF32 (routed_up input)
#pragma unroll
    for (uint32_t m = 0; m < kMaxM; ++m) {
        if (m < M) {
            Input x(j.xa + uint64_t(m) * j.xa_st);
            for (uint32_t i = t; i < j.cols; i += kGemvThreads) {  // a half-wave holds 32 consecutive i (one block)
                float sc;
                const int c = quantize_f32(x.f(i), sc);
                s_bytes(m)[i] = int8_t(c);
                if (!(i & 31u)) s_s[m * kSStride + (i >> 5)] = sc;
            }
        }
    }
}
// attn_q_a_norm (RmsF32 1024 + CanonicalQ8_1) as vj_hy4_mla_straight qstage(): 4-wave group g takes token 4p + g.
DEV void stage_rmsq(const GemvJob& j, uint32_t M, uint32_t t) {
    const uint32_t g = t >> 8, gt = t & 255u;
    for (uint32_t p = 0; p < (M + 3u) / 4u; ++p) {
        const uint32_t m = min(4u * p + g, M - 1u);
        const bool live = 4u * p + g < M;
        const uint64_t gma = j.xb;
        float4 e = __builtin_bit_cast(float4, Input(j.xa + uint64_t(m) * j.xa_st).vec(gt));
        float4 gm = float4{1.f, 1.f, 1.f, 1.f};
        if (gma) gm = reinterpret_cast<const float4*>(gma)[gt];
        float ss = fmaf(e.w, e.w, fmaf(e.z, e.z, fmaf(e.y, e.y, fmaf(e.x, e.x, 0.f))));
        float inv = rsqrtf(block_sum_y(ss, gt, s_part[g]) / j.cols + j.eps);
        if (gma) e = float4{e.x * inv * gm.x, e.y * inv * gm.y, e.z * inv * gm.z, e.w * inv * gm.w};
        Q4 r = q8x4(e, gma ? 1.f : inv);
        unsigned w = r.w;
        int z = dot4(0xFCFCFCFCu, w);
        z += __builtin_amdgcn_ds_swizzle(z, 0x041F);
        z += __builtin_amdgcn_ds_swizzle(z, 0x081F);
        z += __builtin_amdgcn_ds_swizzle(z, 0x101F);
        if (live) {
            reinterpret_cast<unsigned*>(s_q + m * kQStride)[gt] = w;
            if (!(gt & 7u)) { s_s[m * kSStride + gt / 8u] = r.sc; s_z[m * kSStride + gt / 8u] = z; }
        }
    }
}
// ActMulQ8 (SiLU, 512) as vj_hy4_straight act_stage(): 4-wave group g takes token 4p + g.
DEV void stage_swiglu(const GemvJob& j, uint32_t M, uint32_t t) {
    const uint32_t g = t >> 8, gt = t & 255u;
    for (uint32_t p = 0; p < (M + 3u) / 4u; ++p) {
        const uint32_t m = min(4u * p + g, M - 1u);
        const bool live = 4u * p + g < M;
        Input gi(j.xa + uint64_t(m) * j.xa_st), ui(j.xb + uint64_t(m) * j.xb_st);
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            unsigned i = h * 256u + gt;
            float x = gi.f(i);
            float sc;
            int c = quant_code((x / (1.f + __expf(-x))) * ui.f(i), sc);
            if (live) {
                s_bytes(m)[i] = int8_t(c);
                if (!(i & 31u)) s_s[m * kSStride + (i >> 5)] = sc;
            }
        }
    }
}
// z[b] = -4 * sum of block b's 32 codes (the offset of the xor-biased W4 / W3 decodes): exact integers.
DEV void stage_zero_terms(const GemvJob& j, uint32_t M, uint32_t t) {
    const uint32_t nb = j.cols / 32u;
    for (uint32_t idx = t; idx < M * nb; idx += kGemvThreads) {
        const uint32_t m = idx / nb, b = idx - m * nb;
        const uint4 v0 = s_q[m * kQStride + 2u * b], v1 = s_q[m * kQStride + 2u * b + 1u];
        const uint4 fc = {0xFCFCFCFCu, 0xFCFCFCFCu, 0xFCFCFCFCu, 0xFCFCFCFCu};
        s_z[m * kSStride + b] = dot(fc, v0) + dot(fc, v1);
    }
}

// One half-wave row, all M tokens. F selects the lane layout and decode of the M = 1 kernel being matched.
template <uint32_t F>
DEV void gemv_rows(const GemvJob& j, uint32_t M, uint32_t wgi, uint32_t nwg, uint32_t t) {
    const uint32_t sub = t & 31u, nhw = nwg * 32u, nb = j.cols / 32u;
    Weights W(j.w), S(j.s);
    for (uint32_t r = wgi * 32u + (t >> 5); r < j.rows; r += nhw) {
        float acc[kMaxM];
#pragma unroll
        for (uint32_t m = 0; m < kMaxM; ++m) acc[m] = 0.f;
        if constexpr (F == kQ8Half) {
            // Tile<blocks,P,0>: half-block i = sub + 32k, two lanes share one scale, one FMA per half-block
            for (uint32_t i = sub; i < 2u * nb; i += 32u) {
                const uint4 q = W.v4((r * 2u * nb + i) * 16u);
                const unsigned sc = S.h((r * nb + (i >> 1)) * 2u);
                const float d = f16(uint16_t(sc));
#pragma unroll
                for (uint32_t m = 0; m < kMaxM; ++m)
                    if (m < M) acc[m] = fmaf(float(dot(q, s_q[m * kQStride + i])), d * s_s[m * kSStride + (i >> 1)], acc[m]);
            }
        } else if constexpr (F == kQ8Block) {
            // mat<8>: block b = sub + 32k, x = dot(a1, x[2b+1], dot(a0, x[2b])), y = f16(h) * xs[b]
            for (uint32_t b = sub; b < nb; b += 32u) {
                const uint32_t jb = r * nb + b;
                const uint4 a0 = W.v4(jb * 32u), a1 = W.v4(jb * 32u + 16u);
                const float d = f16(uint16_t(S.h(jb * 2u)));
#pragma unroll
                for (uint32_t m = 0; m < kMaxM; ++m)
                    if (m < M) {
                        const float x = float(dot(a1, s_q[m * kQStride + 2u * b + 1u], dot(a0, s_q[m * kQStride + 2u * b])));
                        acc[m] = fmaf(x, d * s_s[m * kSStride + b], acc[m]);
                    }
            }
        } else if constexpr (F == kW4) {
            for (uint32_t b = sub; b < nb; b += 32u) {
                const uint32_t jb = r * nb + b;
                const uint4 w = W.v4(jb * 16u);
                const float d = f16(uint16_t(S.h(jb * 2u)));
#pragma unroll
                for (uint32_t m = 0; m < kMaxM; ++m)
                    if (m < M) {
                        const float x = float(sym4(w, s_q[m * kQStride + 2u * b], s_q[m * kQStride + 2u * b + 1u],
                                                   s_z[m * kSStride + b]));
                        acc[m] = fmaf(x, d * s_s[m * kSStride + b], acc[m]);
                    }
            }
        } else {  // kG3
            for (uint32_t b = sub; b < nb; b += 32u) {
                const uint32_t jb = r * nb + b;
                const uint32_t w0 = W.w(jb * 12u), w1 = W.w(jb * 12u + 4u), w2 = W.w(jb * 12u + 8u);
                const float d = f16(uint16_t(S.h(jb * 2u)));
#pragma unroll
                for (uint32_t m = 0; m < kMaxM; ++m)
                    if (m < M) {
                        const float x = float(sym3(w0, w1, w2, s_q[m * kQStride + 2u * b], s_q[m * kQStride + 2u * b + 1u],
                                                   s_z[m * kSStride + b]));
                        acc[m] = fmaf(x, d * s_s[m * kSStride + b], acc[m]);
                    }
            }
        }
#pragma unroll
        for (uint32_t m = 0; m < kMaxM; ++m)
            if (m < M) {
                const float v = sum32(acc[m]);
                if (!sub) fp(j.out + uint64_t(m) * j.out_st)[r] = v;
            }
    }
}

// vj_hy4_mla_straight key(): row r on one 256-thread group, thread t < 2 nb owns half-block t, a = fmaf(dot, d*xs, 0),
// block_sum (sum32, lane 0 + lane 32, 4 parts). Four rows per WG pass; every thread takes part in every block_sum.
DEV void key_rows(const GemvJob& j, uint32_t M, uint32_t wgi, uint32_t nwg, uint32_t t) {
    const uint32_t g = t >> 8, gt = t & 255u, nb = j.cols / 32u, nh = 2u * nb;
    const uint32_t passes = (j.rows + 4u * nwg - 1u) / (4u * nwg);
    Weights W(j.w), S(j.s);
    for (uint32_t p = 0; p < passes; ++p) {
        const uint32_t r = (p * nwg + wgi) * 4u + g, rr = min(r, j.rows - 1u);
        const uint32_t hb = min(gt, nh - 1u);
        const uint4 q = W.v4((rr * nh + hb) * 16u);
        const float d = f16(uint16_t(S.h((rr * nb + hb / 2u) * 2u)));
        for (uint32_t m = 0; m < M; ++m) {
            float a = 0;
            if (gt < nh) a = fmaf(float(dot(q, s_q[m * kQStride + gt])), d * s_s[m * kSStride + gt / 2u], a);
            a = block_sum_y(a, gt, s_part[g]);
            if (r < j.rows && gt == 0u) fp(j.out + uint64_t(m) * j.out_st)[r] = a;
        }
    }
}

// Router logits (vj_hy4_straight logits()): one wave per row, F32 x staged in 1024-column chunks for all M tokens.
// Lane chain order is the decode order (c = lane + 64k ascending), so chunking does not change any sum.
template <bool BF16>
DEV void router_rows(const GemvJob& j, uint32_t M, uint32_t wgi, uint32_t nwg, uint32_t t) {
    const uint32_t ln = t & 63u, nwv = nwg * 16u, wv = wgi * 16u + (t >> 6);
    const uint32_t chunks = j.cols / 1024u, passes = (j.rows + nwv - 1u) / nwv;
    float4* sx = reinterpret_cast<float4*>(s_q);  // [m][256] float4 per chunk
    Weights W(j.w);
    for (uint32_t p = 0; p < passes; ++p) {
        const uint32_t r = p * nwv + wv;
        const uint32_t rr = min(r, j.rows - 1u);
        float acc[kMaxM];
#pragma unroll
        for (uint32_t m = 0; m < kMaxM; ++m) acc[m] = 0.f;
        for (uint32_t q = 0; q < chunks; ++q) {
            __syncthreads();
            // 4 tokens per pass, vector addresses (x was written by an earlier launch: plain loads are coherent)
            for (uint32_t m = t >> 8; m < M; m += 4u)
                sx[m * 256u + (t & 255u)] = reinterpret_cast<const float4*>(j.xa + uint64_t(m) * j.xa_st)[q * 256u + (t & 255u)];
            __syncthreads();
            if constexpr (BF16) {
#pragma unroll
                for (uint32_t kk = 0; kk < 2u; ++kk) {
                    const uint32_t cl = ln + 64u * kk, c = 128u * q + cl;
                    const uint4 w = W.v4(rr * j.cols * 2u + c * 16u);
#pragma unroll
                    for (uint32_t m = 0; m < kMaxM; ++m)
                        if (m < M) {
                            const float4 x0 = sx[m * 256u + 2u * cl], x1 = sx[m * 256u + 2u * cl + 1u];
                            float a = acc[m];
                            a = fmaf(__uint_as_float(w.x << 16), x0.x, a);
                            a = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, a);
                            a = fmaf(__uint_as_float(w.y << 16), x0.z, a);
                            a = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, a);
                            a = fmaf(__uint_as_float(w.z << 16), x1.x, a);
                            a = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, a);
                            a = fmaf(__uint_as_float(w.w << 16), x1.z, a);
                            a = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, a);
                            acc[m] = a;
                        }
                }
            } else {
                const float2* sx2 = reinterpret_cast<const float2*>(sx);
                for (uint32_t kk = 0; kk < 8u; ++kk) {
                    const uint32_t il = ln + 64u * kk, i = 512u * q + il;
                    const float2 b = __builtin_bit_cast(float2, __builtin_amdgcn_raw_buffer_load_b64(W.r, rr * j.cols * 4u + i * 8u, 0, 3));
#pragma unroll
                    for (uint32_t m = 0; m < kMaxM; ++m)
                        if (m < M) {
                            const float2 v = sx2[m * 512u + il];
                            acc[m] = fmaf(b.x, v.x, acc[m]);
                            acc[m] = fmaf(b.y, v.y, acc[m]);
                        }
                }
            }
        }
        if (r < j.rows) {
            const float bias = j.bias ? fp(j.bias)[r] : 0.f;
            float* o = fp(j.out) + r;  // per-lane address: no scalar pointer per token
#pragma unroll
            for (uint32_t m = 0; m < kMaxM; ++m)
                if (m < M) {
                    const float v = sum64(acc[m]);
                    if (!ln) *reinterpret_cast<float*>(reinterpret_cast<char*>(o) + uint64_t(m) * j.out_st) = v + bias;
                }
        }
    }
}

// Workgroup -> job (scalar). Returns false for a spare WG or a refused descriptor.
DEV bool pick_job(const GemvDesc* desc, uint32_t M, uint32_t* status, GemvJob& j, uint32_t& wgi, uint32_t& nwg) {
    using CK = __attribute__((address_space(4))) const GemvJob;
    const uint32_t wg = blockIdx.x;
    const uint32_t njobs = u32s(desc->njobs);
    if (M == 0u || M > kMaxM || njobs == 0u || njobs > kMaxJobs) { refuse(status); return false; }
    uint32_t ji = kMaxJobs;
    for (uint32_t k = 0; k < njobs; ++k)
        if (wg >= desc->job[k].wg0 && wg < desc->job[k].wg1) ji = k;
    ji = u32s(ji);
    if (ji >= kMaxJobs) return false;
    j = *reinterpret_cast<CK*>(reinterpret_cast<uint64_t>(&desc->job[ji]));
    if (!gemv_job_fits(j.cols, j.fmt, j.stage)) { refuse(status); return false; }
    wgi = wg - j.wg0;
    nwg = j.wg1 - j.wg0;
    return true;
}
DEV void stage_any(const GemvJob& j, uint32_t M, uint32_t t) {
    if (j.stage == kStageQ8) stage_q8(j, M, t);
    else if (j.stage == kStageQuant) stage_quant(j, M, t);
    else if (j.stage == kStageRmsQ) stage_rmsq(j, M, t);
    else stage_swiglu(j, M, t);
    __syncthreads();
}
}  // namespace

// Q8_0 weights: half-block lanes (FFN Tile order) or block lanes (MLA mat<8> order).
extern "C" __global__ __launch_bounds__(1024, 1) void vj_hy4b_gemv(const GemvDesc* __restrict__ desc, uint32_t M,
                                                                    uint32_t /*pos0*/, uint32_t* __restrict__ status) {
    GemvJob j; uint32_t wgi, nwg;
    if (!pick_job(desc, M, status, j, wgi, nwg)) return;
    if (j.fmt != kQ8Half && j.fmt != kQ8Block && j.fmt != kQ8Key) { refuse(status); return; }
    stage_any(j, M, threadIdx.x);
    if (j.fmt == kQ8Half) gemv_rows<kQ8Half>(j, M, wgi, nwg, threadIdx.x);
    else if (j.fmt == kQ8Block) gemv_rows<kQ8Block>(j, M, wgi, nwg, threadIdx.x);
    else key_rows(j, M, wgi, nwg, threadIdx.x);
}
// VJ_Q4_DOT8 W4 / VJ_G3_S32 G3 weights (xor-biased decodes need the per-block zero term).
extern "C" __global__ __launch_bounds__(1024, 1) void vj_hy4b_gemv_w(const GemvDesc* __restrict__ desc, uint32_t M,
                                                                      uint32_t /*pos0*/, uint32_t* __restrict__ status) {
    GemvJob j; uint32_t wgi, nwg;
    if (!pick_job(desc, M, status, j, wgi, nwg)) return;
    if (j.fmt != kW4 && j.fmt != kG3) { refuse(status); return; }
    stage_any(j, M, threadIdx.x);
    if (j.stage != kStageRmsQ) {
        stage_zero_terms(j, M, threadIdx.x);
        __syncthreads();
    }
    if (j.fmt == kW4) gemv_rows<kW4>(j, M, wgi, nwg, threadIdx.x);
    else gemv_rows<kG3>(j, M, wgi, nwg, threadIdx.x);
}
// MoE router logits (BF16 / F32 weights, F32 activation, + bias).
extern "C" __global__ __launch_bounds__(1024, 1) void vj_hy4b_router(const GemvDesc* __restrict__ desc, uint32_t M,
                                                                      uint32_t /*pos0*/, uint32_t* __restrict__ status) {
    GemvJob j; uint32_t wgi, nwg;
    if (!pick_job(desc, M, status, j, wgi, nwg)) return;
    if (j.fmt == kBf16) router_rows<true>(j, M, wgi, nwg, threadIdx.x);
    else if (j.fmt == kF32) router_rows<false>(j, M, wgi, nwg, threadIdx.x);
    else refuse(status);
}

// ================================================================================================================
// vj_hy4b_absorb_kv
// ================================================================================================================
namespace {
__shared__ uint4 a_q[kMaxM * 48];  // q_nope of this WG's head, all tokens (192 f32 each)
__shared__ float a_part[4];
__shared__ float a_kv[512], a_rk[64];

// vj_hy4_mla_straight absorb(), one weight decode for all M tokens (per token: the same blk() chain, swizzles).
DEV void absorb_mt(const AbsorbKvDesc& d, uint32_t M, uint32_t wg, uint32_t t) {
    const unsigned e = wg * 64 + t / 4, k = t & 3, head = wg / 8;
    const uint64_t pq = d.wq, ps = d.ws, pf = d.wf;
    const bool w4 = ps != 0;
    const unsigned bits = w4 ? 4 : 8, qstep = w4 ? 16 : 34, row = e * (w4 ? 96 : 204) + (w4 ? 4 * k : 2 + 8 * k) + unsigned(pq & 3);
    unsigned d0[6] = {}, d1[6] = {}, d2[6] = {}, h[6] = {};
    if (pq) {
        Input wq(pq & ~3ull), wd(w4 ? ps : pq);
#pragma unroll
        for (unsigned b = 0; b < 6; b++) {
            auto v = __builtin_amdgcn_raw_buffer_load_b96(wq.r, (row + b * qstep) & ~3u, 0, 3);
            d0[b] = v[0]; d1[b] = v[1]; d2[b] = v[2];
            h[b] = __builtin_amdgcn_raw_buffer_load_b16(wd.r, (e * 6 + b) * (w4 ? 2 : 34), 0, 3);
        }
#pragma unroll
        for (unsigned b = 0; b < 6; b++) {  // token-invariant: aligned code words and the f32 scale
            unsigned sh = (row + b * qstep) & 3, lo = __builtin_amdgcn_alignbyte(d1[b], d0[b], sh),
                     hi = w4 ? lo >> 16 : __builtin_amdgcn_alignbyte(d2[b], d1[b], sh);
            d0[b] = lo; d1[b] = hi; h[b] = __float_as_uint(f16(uint16_t(h[b])));
        }
    }
#pragma unroll
    for (uint32_t m = 0; m < kMaxM; ++m)
        if (m < M && t < 48u) a_q[m * 48u + t] = Input(d.q + uint64_t(m) * d.q_st).vec(head * 48u + t);
    __syncthreads();
    // Token-outer: the decoded weights (d*/h, 24 VGPRs) stay resident; each token replays absorb()'s exact chain.
#pragma nounroll
    for (uint32_t m = 0; m < M; ++m) {
        const float4* lq = reinterpret_cast<const float4*>(a_q + m * 48u) + 2 * k;
        float acc = 0.f;
        auto blk = [&](unsigned b, float4 x0, float4 x1, float dd) {
            float4 q0 = lq[b * 8], q1 = lq[b * 8 + 1];
            float sb = x0.x * q0.x;
            sb = fmaf(x0.y, q0.y, sb); sb = fmaf(x0.z, q0.z, sb); sb = fmaf(x0.w, q0.w, sb);
            sb = fmaf(x1.x, q1.x, sb); sb = fmaf(x1.y, q1.y, sb); sb = fmaf(x1.z, q1.z, sb); sb = fmaf(x1.w, q1.w, sb);
            acc = fmaf(sb, dd, acc);
        };
        if (pq) {
            // Opaque per iteration: keeps the 12 aligned code words + 6 scales resident and stops LICM from hoisting
            // 48 decoded floats out of the token loop (79 VGPRs -> spills).
#pragma unroll
            for (unsigned b = 0; b < 6; b++) asm volatile("" : "+v"(d0[b]), "+v"(d1[b]), "+v"(h[b]));
#pragma unroll
            for (unsigned b = 0; b < 6; b++) {
                const unsigned lo = d0[b], hi = d1[b];
                const float4 x0 = float4{float(int(__builtin_amdgcn_sbfe(lo, 0, bits))), float(int(__builtin_amdgcn_sbfe(lo, bits, bits))),
                                         float(int(__builtin_amdgcn_sbfe(lo, 2 * bits, bits))), float(int(__builtin_amdgcn_sbfe(lo, 3 * bits, bits)))};
                const float4 x1 = float4{float(int(__builtin_amdgcn_sbfe(hi, 0, bits))), float(int(__builtin_amdgcn_sbfe(hi, bits, bits))),
                                         float(int(__builtin_amdgcn_sbfe(hi, 2 * bits, bits))), float(int(__builtin_amdgcn_sbfe(hi, 3 * bits, bits)))};
                blk(b, x0, x1, __uint_as_float(h[b]));
                asm volatile("" ::: "memory");  // keep each block's 8 LDS q reads next to their use
            }
        } else {  // F32 absorb weights (unquantized fallback): re-read per token, L1/L2 hits after token 0
            Input wf(pf);
            const unsigned o = (e * 48 + 2 * k) * 16;
#pragma nounroll
            for (unsigned b = 0; b < 6; b++) {
                const float4 x0 = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(wf.r, o + b * 128, 0, 3));
                const float4 x1 = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(wf.r, o + b * 128 + 16, 0, 3));
                blk(b, x0, x1, 1.f);
            }
        }
        acc += swz<0x041F>(acc);
        acc += swz<0x081F>(acc);
        if (!k) fp(d.out + uint64_t(m) * d.out_st)[e] = acc;
    }
}

// Token m's latent: norm(p14) (vj_hy4_mla_straight norm, cols 512), rotate(p15) (1 head, position pos), store_kv(p23).
DEV void kv_token(const AbsorbKvDesc& d, uint32_t m, uint32_t pos, uint32_t t, uint32_t* status) {
    const uint64_t g = d.kv_gamma;
    Input x(d.kv_in + uint64_t(m) * d.kv_in_st);
    float v0 = x.f(t), v1 = x.f(t + 256u);
    float gm0 = g ? fp(g)[t] : 1.f, gm1 = g ? fp(g)[t + 256u] : 1.f, ss = 0;
    for (unsigned k = t; k < 512u / 4u; k += 256) {
        float4 e = __builtin_bit_cast(float4, x.vec(k));
        ss = fmaf(e.w, e.w, fmaf(e.z, e.z, fmaf(e.y, e.y, fmaf(e.x, e.x, ss))));
    }
    float inv = rsqrtf(block_sum_y(ss, t, a_part) / 512u + d.kv_eps);
    if (g) { v0 = v0 * inv * gm0; v1 = v1 * inv * gm1; }
    const float o0 = g ? v0 : v0 * inv, o1 = g ? v1 : v1 * inv;
    a_kv[t] = o0;
    a_kv[t + 256u] = o1;
    fp(d.kv_out + uint64_t(m) * d.kv_out_st)[t] = o0;
    fp(d.kv_out + uint64_t(m) * d.kv_out_st)[t + 256u] = o1;
    if (t < 32u) {
        Input r(d.rk + uint64_t(m) * d.rk_st);
        float a = r.f(t), b = r.f(t + 32u), s, c;
        float angle = float(pos) * fp(d.rope_freq)[t];
        sincosf(angle, &s, &c);
        const float y0 = a * c - b * s, y1 = a * s + b * c;
        a_rk[t] = y0;
        a_rk[t + 32u] = y1;
        fp(d.rk + uint64_t(m) * d.rk_st)[t] = y0;
        fp(d.rk + uint64_t(m) * d.rk_st)[t + 32u] = y1;
    }
    __syncthreads();
    if (pos >= d.page_tokens || *reinterpret_cast<const unsigned*>(d.page_table)) {
        refuse(status);
        return;
    }
    auto kc = reinterpret_cast<uint16_t*>(d.k_cache), vc = reinterpret_cast<uint16_t*>(d.v_cache);
    kc[uint64_t(pos) * 512u + t] = __half_as_ushort(__float2half_rn(a_kv[t]));
    kc[uint64_t(pos) * 512u + t + 256u] = __half_as_ushort(__float2half_rn(a_kv[t + 256u]));
    if (t < 64u) vc[uint64_t(pos) * 64u + t] = __half_as_ushort(__float2half_rn(a_rk[t]));
}
}  // namespace

extern "C" __global__ __launch_bounds__(256, 4) void vj_hy4b_absorb_kv(const AbsorbKvDesc* __restrict__ desc, uint32_t M,
                                                                     uint32_t pos0, uint32_t* __restrict__ status) {
    using CK = __attribute__((address_space(4))) const AbsorbKvDesc;
    const AbsorbKvDesc d = *reinterpret_cast<CK*>(reinterpret_cast<uint64_t>(desc));
    const uint32_t wg = blockIdx.x, t = threadIdx.x, nabs = d.heads * 8u;
    if (M == 0u || M > kMaxM || d.heads == 0u || d.heads > 22u) { refuse(status); return; }
    if (wg < nabs) absorb_mt(d, M, wg, t);
    else if (wg - nabs < M) kv_token(d, wg - nabs, pos0 + (wg - nabs), t, status);
}

// ================================================================================================================
// vj_hy4b_attend: vj_hy4_mla_straight attend() for (head h, token m), causal length pos0 + m + 1
// ================================================================================================================
namespace {
#ifndef SU
#define SU 3
#endif
#ifndef VU
#define VU 8
#endif
DEV float cache(Input x, unsigned i) {
    unsigned v = __builtin_amdgcn_raw_buffer_load_b32(x.r, (i / 2) * 4, 0, 1);
    return f16(v >> ((i & 1) * 16));
}
__shared__ float s_w[256 + 4 * SU - 4], s_mx[4];

DEV void attend_one(const AttendDesc& a, unsigned h, unsigned m, unsigned n, unsigned pos, unsigned t) {
    unsigned ln = t & 63, wave = __builtin_amdgcn_readfirstlane(t >> 6);
    uint64_t base = a.query + uint64_t(m) * a.q_st + h * 2048;
    float2 qa[4];
    Input q(base);
#pragma unroll
    for (unsigned j = 0; j < 4; j++) qa[j] = q.pair(j * 64 + ln);
    // p20 QkNormRopeKv (SkipRms, h heads x 64) at position pos, rotate() of vj_hy4_mla_straight, for this lane's pair
    float2 qr;
    {
        Input r(a.rot + uint64_t(m) * a.r_st);
        const unsigned l2 = ln & 31, e0 = 2 * l2;
        float o[2];
#pragma unroll
        for (unsigned u = 0; u < 2; ++u) {
            const unsigned e = e0 + u, i = e & 31;  // rotate() index i (i%32 picks the frequency)
            float av = r.f(h * 64 + i), bv = r.f(h * 64 + i + 32), s, c;
            float angle = float(pos) * fp(a.rope_freq)[i];
            sincosf(angle, &s, &c);
            o[u] = e < 32 ? av * c - bv * s : av * s + bv * c;
        }
        qr = float2{o[0], o[1]};
    }
    if (ln >= 32) qr = float2{0.f, 0.f};
    float mx = a.sinks ? fp(a.sinks)[h] : -INFINITY, den = a.sinks ? 1 : 0;
    float x = 0, y = 0, scale = a.scale;
    for (unsigned c0 = __builtin_amdgcn_readfirstlane(math::window_start(n, a.window)); c0 < n; c0 += 256) {
        unsigned len = min(n - c0, 256u);
        Input l(a.latent + uint64_t(c0) * 1024), r(a.rot_key + uint64_t(c0) * 128);
#pragma nounroll
        for (unsigned k = wave; k < len; k += 4 * SU) {
            unsigned w[SU][5];
#pragma unroll
            for (unsigned u = 0; u < SU; u++) {
                unsigned kk = min(k + 4 * u, len - 1);
#pragma unroll
                for (unsigned j = 0; j < 4; j++) w[u][j] = __builtin_amdgcn_raw_buffer_load_b32(l.r, (j * 64 + ln) * 4, kk * 1024, 1);
                w[u][4] = __builtin_amdgcn_raw_buffer_load_b32(r.r, (ln & 31) * 4, kk * 128, 1);
            }
#pragma unroll
            for (unsigned u = 0; u < SU; u++) asm volatile("" ::"v"(w[u][0]), "v"(w[u][1]), "v"(w[u][2]), "v"(w[u][3]), "v"(w[u][4]));
            float sc[SU];
#pragma unroll
            for (unsigned u = 0; u < SU; u++) {
                sc[u] = 0;
#pragma unroll
                for (unsigned j = 0; j < 4; j++) sc[u] = fmaf(qa[j].y, f16(w[u][j] >> 16), fmaf(qa[j].x, f16(w[u][j]), sc[u]));
                sc[u] = fmaf(qr.y, f16(w[u][4] >> 16), fmaf(qr.x, f16(w[u][4]), sc[u]));
            }
#pragma unroll
            for (unsigned u = 0; u < SU; u++) sc[u] += swz<0x401F>(sc[u]);
#pragma unroll
            for (unsigned u = 0; u < SU; u++) sc[u] += swz<0x201F>(sc[u]);
#pragma unroll
            for (unsigned u = 0; u < SU; u++) sc[u] += swz<0x101F>(sc[u]);
#pragma unroll
            for (unsigned u = 0; u < SU; u++) sc[u] += swz<0x081F>(sc[u]);
#pragma unroll
            for (unsigned u = 0; u < SU; u++) sc[u] += swz<0x041F>(sc[u]);
            if (!ln) {
#pragma unroll
                for (unsigned u = 0; u < SU; u++) s_w[k + 4 * u] = (lane(sc[u], 0) + lane(sc[u], 32)) * scale;
            }
        }
        __syncthreads();
        float sv = t < len ? s_w[t] : -INFINITY, cm = max32(sv);
        if (!ln) s_mx[wave] = fmaxf(lane(cm, 0), lane(cm, 32));
        __syncthreads();
        cm = fmaxf(fmaxf(s_mx[0], s_mx[1]), fmaxf(s_mx[2], s_mx[3]));
        float next = fmaxf(mx, cm);
        float keep = isinf(mx) ? 0 : __expf(mx - next);
        s_w[t] = t < len ? __expf(sv - next) : 0.f;
        __syncthreads();
        mx = next; den *= keep; x *= keep; y *= keep;
        for (unsigned k = 0; k < len; k += VU) {
            unsigned pu[VU];
#pragma unroll
            for (unsigned e = 0; e < VU; e++) pu[e] = __builtin_amdgcn_raw_buffer_load_b32(l.r, t * 4, min(k + e, len - 1) * 1024, 1);
#pragma unroll
            for (unsigned e = 0; e < VU; e++) {
                float w = s_w[k + e];
                den += w;
                x = fmaf(w, f16(pu[e]), x);
                y = fmaf(w, f16(pu[e] >> 16), y);
            }
        }
        __syncthreads();
    }
    float inv = den > 0 ? 1.f / den : 0;
    x *= inv; y *= inv;
    float qm = fmaxf(fabsf(x), fabsf(y));
    qm = fmaxf(qm, swz<0x041F>(qm)); qm = fmaxf(qm, swz<0x081F>(qm)); qm = fmaxf(qm, swz<0x101F>(qm)); qm = fmaxf(qm, swz<0x201F>(qm));
    float id = qm > 0 ? 127.f / qm : 0.f;
    reinterpret_cast<uint16_t*>(base)[t] = uint16_t((max(-127, min(127, __float2int_rn(x * id))) & 255) |
                                                    (max(-127, min(127, __float2int_rn(y * id))) << 8));
    if (!(t & 15)) fp(base + 512)[t / 16] = qm * (1.f / 127.f) * 1.f;
}
}  // namespace

extern "C" __global__ __launch_bounds__(256, 4) void vj_hy4b_attend(const AttendDesc* __restrict__ desc, uint32_t M,
                                                                     uint32_t pos0, uint32_t* __restrict__ status) {
    using CK = __attribute__((address_space(4))) const AttendDesc;
    const AttendDesc a = *reinterpret_cast<CK*>(reinterpret_cast<uint64_t>(desc));
    if (M == 0u || M > kMaxM || a.heads == 0u || a.heads > 22u) { refuse(status); return; }
    const uint32_t wg = blockIdx.x, m = wg / a.heads, h = wg - m * a.heads;
    if (m >= M) return;
    attend_one(a, h, m, causal_tokens(pos0, m), pos0 + m, threadIdx.x);
}

// ================================================================================================================
// vj_hy4b_value_gate: vj_hy4_mla_straight value_gate() with the 8 rows' weights loaded once for all M tokens
// ================================================================================================================
namespace {
__shared__ float v_local[kMaxM][32];
template <bool q8>
DEV void vg_rows(const ValueGateDesc& a, uint32_t M, unsigned wg, unsigned t) {
    const unsigned ln = t & 63, wave = t >> 6, b = ln / 4;
    uint64_t vp = a.value_proj;
    Input w(vp & ~3ull);
    unsigned row = wg * 32 + wave, so = unsigned(vp & 3) + row * 544 + b * 34, off = so + 2 + (ln % 4) * 8, sh = off & 3;
    unsigned d0[8], d1[8], d2[8], h[8];
    if constexpr (q8) {
#pragma unroll
        for (unsigned r = 0; r < 8; r++) {
            auto v = __builtin_amdgcn_raw_buffer_load_b96(w.r, (off & ~3u) + r * 2176, 0, 3);
            d0[r] = v[0]; d1[r] = v[1]; d2[r] = v[2];
            h[r] = __builtin_amdgcn_raw_buffer_load_b16(w.r, so + r * 2176, 0, 3);
        }
#pragma unroll
        for (unsigned r = 0; r < 8; r++) {  // align once (token-invariant): d0 = low 4 codes, d1 = high 4 codes
            const unsigned u = __builtin_amdgcn_alignbyte(d1[r], d0[r], sh), v = __builtin_amdgcn_alignbyte(d2[r], d1[r], sh);
            d0[r] = u; d1[r] = v;
        }
    } else {
        unsigned qo = row * 256 + ln * 4, ho = a.heads * 65536 + row * 32 + b * 2;
#pragma unroll
        for (unsigned r = 0; r < 8; r++) {
            d0[r] = __builtin_amdgcn_raw_buffer_load_b32(w.r, qo + r * 1024, 0, 3);
            d1[r] = d2[r] = 0;
            (void)d2[r];
            h[r] = __builtin_amdgcn_raw_buffer_load_b16(w.r, ho + r * 128, 0, 3);
        }
    }
#pragma nounroll
    for (uint32_t m = 0; m < M; ++m) {
        Input x(a.query + uint64_t(m) * a.q_st + (wg / 8) * 2048);
        uint2 q = __builtin_bit_cast(uint2, x.pair(ln));
        float xs = x.f(128 + b);
        float acc[8];
        if constexpr (q8) {
#pragma unroll
            for (unsigned r = 0; r < 8; r++) {
                acc[r] = (f16(h[r]) * xs) * float(dot4(d1[r], q.y, dot4(d0[r], q.x)));
            }
        } else {
            constexpr unsigned lo = 0x0F0F0F0Fu;
            unsigned xe = __builtin_amdgcn_perm(q.y, q.x, 0x06040200u), xo = __builtin_amdgcn_perm(q.y, q.x, 0x07050301u);
            int z = dot4(0xF8F8F8F8u, q.y, dot4(0xF8F8F8F8u, q.x));
#pragma unroll
            for (unsigned r = 0; r < 8; r++) {
                unsigned u = d0[r] ^ 0x88888888u;
                acc[r] = (f16(h[r]) * xs) * float(dot4(u >> 4 & lo, xo, dot4(u & lo, xe, z)));
            }
        }
#pragma unroll
        for (unsigned r = 0; r < 8; r++) acc[r] += __shfl_xor(acc[r], 32);
#pragma unroll
        for (unsigned r = 0; r < 8; r++) acc[r] += swz<0x401F>(acc[r]);
#pragma unroll
        for (unsigned r = 0; r < 8; r++) acc[r] += swz<0x201F>(acc[r]);
#pragma unroll
        for (unsigned r = 0; r < 8; r++) acc[r] += swz<0x101F>(acc[r]);
#pragma unroll
        for (unsigned r = 0; r < 8; r++) acc[r] += swz<0x081F>(acc[r]);
#pragma unroll
        for (unsigned r = 0; r < 8; r++) acc[r] += swz<0x041F>(acc[r]);
        if (!ln) {
#pragma unroll
            for (unsigned r = 0; r < 8; r++) v_local[m][wave + 4 * r] = acc[r];
        }
    }
}
}
extern "C" __global__ __launch_bounds__(256, 4) void vj_hy4b_value_gate(const ValueGateDesc* __restrict__ desc, uint32_t M,
                                                                         uint32_t /*pos0*/, uint32_t* __restrict__ status) {
    using CK = __attribute__((address_space(4))) const ValueGateDesc;
    const ValueGateDesc a = *reinterpret_cast<CK*>(reinterpret_cast<uint64_t>(desc));
    if (M == 0u || M > kMaxM || a.heads == 0u || a.heads > 22u || (a.enc != 8u && a.enc != 4u)) { refuse(status); return; }
    const unsigned wg = blockIdx.x, t = threadIdx.x;
    if (wg >= a.heads * 8u) return;
    if (a.enc == 8) vg_rows<true>(a, M, wg, t);
    else vg_rows<false>(a, M, wg, t);
    __syncthreads();
    // GatedNorm GateOnly + Q8 of 32 rows per token: thread t = 32 m + j, quant() of vj_hy4_mla_straight
    //
    // Opus AH: m = t >> 5 is NOT wave-uniform: every 64-lane wave holds two tokens (lanes 0..31 = token 2w, lanes
    // 32..63 = token 2w + 1). Input() scalarizes its base with readfirstlane, so the old
    // `Input(a.gate + m * a.gate_st)` gave lanes 32..63 lane 0's base and every ODD token read the gate logits of
    // token m - 1 (token 0 always right). That is the slot-1 doubling of Pass-33a: in all 42 attention layers token 1's
    // value was gated by sigmoid(gate of token 0). Fix: keep the wave-uniform token-0 base in the buffer descriptor and
    // move the per-token stride into the per-lane byte offset (same GLC load, same value for token 2w).
    const uint32_t m = t >> 5, j = t & 31u;
    if (m < M) {
        const float gv = __uint_as_float(Input(a.gate).w(m * a.gate_st + (wg * 32u + j) * 4u));
        const float v = v_local[m][j] * math::sigmoid(gv);
        const unsigned i = wg * 32 + j;
        float mx = max32(fabsf(v));
        float id = mx > 0 ? 127.f / mx : 0.f;
        reinterpret_cast<int8_t*>(a.q8 + uint64_t(m) * a.q8_st)[i] = max(-127, min(127, __float2int_rn(v * id)));
        if (!(i & 31)) fp(a.s8 + uint64_t(m) * a.s8_st)[i >> 5] = mx * (1.f / 127.f) * 1.f;
    }
}
