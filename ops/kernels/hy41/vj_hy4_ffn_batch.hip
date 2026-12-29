// SPDX-License-Identifier: AGPL-3.0-only
// Opus AC: Hy4-Flash HC bridge for M = 1..8 tokens per launch.
//
//   vj_hy4b_hc   grid = [P: M WGs][A: 96 | 192 WGs][B: M WGs], 256 threads.
//     P  (token m): PostNormHcPost (MLA, vj_hy4_mla_straight post) or ResidualPostNormHcPost (FFN,
//                   vj_hy4_ffn_post_straight project-partials + post): hc[c][i] += norm(x)[i] * w[c].
//     A  (all M):   the next block's HcNorm(HcFlat) + 8 x 12288 F32 mix GEMV partials. The mix weights are
//                   loaded once and dotted with every token (MLA: mix_part, 96 WGs; FFN: mix, 192 WGs).
//     B  (token m): MLA hc_norm (one WG, as vj_hy4_mla_straight) or FFN reduce_norm (the 12 WGs of
//                   vj_hy4_straight replayed by one WG in the same order): mixes, HC reduce, RMS, Q8 (+F32).
//   Every token's arithmetic is the M = 1 kernel's, op for op; only the work placement differs.
#include "vj_hy4_batch_dev.hiph"

using namespace vjb;

namespace {
__shared__ float h_part[9 * 4], h_coeff[4], h_weight[4], h_bs[4];

// ---------------------------------------------------------------------------------------------------------------- P
// vj_hy4_mla_straight post(): the 12 tile sums of squares come from exchange()'s block_sum over each 256-element tile.
DEV void post_mla(const HcPost& h, uint32_t m, uint32_t t) {
    Input x(h.x + uint64_t(m) * h.x_st), mixes(h.mixes + uint64_t(m) * h.mixes_st), hc(h.hc + uint64_t(m) * h.hc_st);
    if (t < 4) {
        float z = mixes.f(4 + t) * fp(h.wsc)[1] + fp(h.wbias)[4 + t];
        h_weight[t] = h.aux_f * math::sigmoid(z) + h.hc_eps;
    }
    float s = 0;
#pragma nounroll
    for (uint32_t w = 0; w < 12; ++w) {
        const float xv = x.f(w * 256u + t);
        s += block_sum_y(xv * xv, t, h_bs);  // sum12: 0 + p0 + ... + p11, tile order
    }
    float inv = rsqrtf(s / 3072u + h.eps);
    float* o = fp(h.hc + uint64_t(m) * h.hc_st);
#pragma nounroll
    for (uint32_t w = 0; w < 12; ++w) {
        unsigned i = w * 256 + t;
        float v = x.f(i) * inv * fp(h.gamma)[i];
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            unsigned k = j * 3072 + i;
            o[k] = fmaf(v, h_weight[j], hc.f(k));
        }
    }
}
// vj_hy4_ffn_post_straight: project WG w's partial = ((p0+p1)+p2)+p3, p = half-wave pair of (mu+sd)^2 row sums;
// post(): block_sum over the 240 partials (thread t < 240 owns WG t's partial here).
// The residual addend is OPTIONAL: the site's post norm and HcPost are separate program ops and the FFN residual add
// is its own ResidualAddF32 op (norms over the already-summed block output), so the host passes add == 0. Reading
// `sd` then would build a base-0 buffer descriptor and pull 12 KiB of unrelated VA space into the RMS and into every
// hc stream element, so an absent addend must dispatch to the single-operand post, op for op.
DEV void post_ffn(const HcPost& h, uint32_t m, uint32_t t) {
    if (!h.add) { post_mla(h, m, t); return; }
    Input mu(h.x + uint64_t(m) * h.x_st), sd(h.add + uint64_t(m) * h.add_st), mixes(h.mixes + uint64_t(m) * h.mixes_st),
        hc(h.hc + uint64_t(m) * h.hc_st);
    if (t < 4) {
        float z = mixes.f(4 + t) * fp(h.wsc)[1] + fp(h.wbias)[4 + t];
        h_weight[t] = h.aux_f * math::sigmoid(z) + h.hc_eps;
    }
    float part = 0.f;
    if (t < 240u) {
        float pw[4];
#pragma unroll
        for (unsigned q = 0; q < 4; ++q) {
            float eh[2];
#pragma unroll
            for (unsigned u = 0; u < 2; ++u) {
                const unsigned r = t * 8 + 2 * q + u;  // half-wave 2q+u of project WG t
                const bool two = r < 3072 - 1920;
                const unsigned r2 = two ? r + 1920 : r;
                float e = 0, v = mu.f(r) + sd.f(r);
                e = fmaf(v, v, e);
                v = mu.f(r2) + sd.f(r2);
                eh[u] = two ? fmaf(v, v, e) : e;
            }
            pw[q] = eh[0] + eh[1];  // wave q's sum<64> of lanes 0 and 32 (the other lanes add +0)
        }
        part = pw[0] + pw[1] + pw[2] + pw[3];
    }
    float ss = block_sum_f(part, t, h_bs);
    float inv = rsqrtf(ss / 3072u + h.eps);
    float* o = fp(h.hc + uint64_t(m) * h.hc_st);
#pragma nounroll
    for (uint32_t w = 0; w < 12; ++w) {
        unsigned i = w * 256 + t;
        float v = (mu.f(i) + sd.f(i)) * inv * fp(h.gamma)[i];
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            unsigned k = j * 3072 + i;
            o[k] = fmaf(v, h_weight[j], hc.f(k));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------- A
// vj_hy4_mla_straight mix_part: WG owns 32 float4 of x, half-wave r = mix row r, half-wave 0 also sum of squares.
DEV void mix_mla(const HcDesc& d, uint32_t M, uint32_t wg, uint32_t t) {
    const HcPre& p = d.pre;
    unsigned row = t >> 5, k = wg * 32 + (t & 31);
    float4 b = reinterpret_cast<const float4*>(p.mixw)[row * 3072 + k];  // once for all tokens
#pragma nounroll
    for (uint32_t m = 0; m < M; ++m) {
        float4 v = __builtin_bit_cast(float4, Input(p.hc + uint64_t(m) * p.hc_st).vec(k));
        float a = v.x * b.x, s = v.x * v.x;
        a = fmaf(v.y, b.y, a); s = fmaf(v.y, v.y, s);
        a = fmaf(v.z, b.z, a); s = fmaf(v.z, v.z, s);
        a = fmaf(v.w, b.w, a); s = fmaf(v.w, v.w, s);
        a = sum32(a); s = sum32(s);
        float* part = fp(d.partials) + m * kHcPartStride + wg * 9;
        if (!(t & 31)) part[row] = a;
        if (!t) part[8] = s;
    }
}
// vj_hy4_straight mix: 192 WGs x 64 columns, wave w owns mix rows 2w and 2w+1; partials [9][192].
DEV void mix_ffn(const HcDesc& d, uint32_t M, uint32_t wg, uint32_t t) {
    const HcPre& p = d.pre;
    unsigned lane = t & 63, wave = t >> 6, col = wg * 64 + lane;
    auto w = reinterpret_cast<const float*>(p.mixw) + col;
    const float w0 = w[(2 * wave) * 12288], w1 = w[(2 * wave + 1) * 12288];  // once for all tokens
#pragma nounroll
    for (uint32_t m = 0; m < M; ++m) {
        float v = Input(p.hc + uint64_t(m) * p.hc_st).f(col);
        float d0 = sum64(v * w0);
        float d1 = sum64(v * w1);
        float ss = sum64(v * v);
        if (!lane) {
            float* s = fp(d.partials) + m * kHcPartStride + wg;
            s[(2 * wave) * kHcMixWgsFfn] = d0;
            s[(2 * wave + 1) * kHcMixWgsFfn] = d1;
            if (!wave) s[8 * kHcMixWgsFfn] = ss;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------- B
// vj_hy4_mla_straight hc_norm (WG 0), token m.
DEV void norm_mla(const HcDesc& d, uint32_t m, uint32_t t) {
    const HcPre& p = d.pre;
    unsigned g = t >> 5, l = t & 31;
    Input mp(d.partials + uint64_t(m) * kHcPartStride * 4u);
    float a = 0, s = 0;
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        a += mp.f((l + 32 * j) * 9 + g);
        s += mp.f((l + 32 * j) * 9 + 8);
    }
    a = sum32(a); s = sum32(s);
    float mix = a * math::rms_inv(s, 12288, p.hc_eps) + (p.mixb ? fp(p.mixb)[g] : 0.f);
    if (!l) {
        fp(p.mixes + uint64_t(m) * p.mixes_st)[g] = mix;
        if (g < 4) h_coeff[g] = math::sigmoid(mix * fp(p.red_scale)[0] + fp(p.red_bias)[g]) + p.red_eps;
    }
    __syncthreads();
    Input x(p.hc + uint64_t(m) * p.hc_st);
    float fc[3][4], ss = 0;
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
#pragma unroll
        for (unsigned e = 0; e < 4; ++e) fc[j][e] = 0;
#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            float4 v = __builtin_bit_cast(float4, x.vec(c * 768 + j * 256 + t));
            float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (unsigned e = 0; e < 4; ++e) fc[j][e] += vv[e] * h_coeff[c];
        }
#pragma unroll
        for (unsigned e = 0; e < 4; ++e) ss = fmaf(fc[j][e], fc[j][e], ss);
    }
    float inv = rsqrtf(block_sum_y(ss, t, h_bs) / 3072.f + p.rms_eps);
    auto q8 = reinterpret_cast<unsigned*>(p.q8 + uint64_t(m) * p.q8_st);
    float* s8 = fp(p.s8 + uint64_t(m) * p.s8_st);
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        unsigned i4 = j * 256 + t;
        float4 v = float4{fc[j][0], fc[j][1], fc[j][2], fc[j][3]};
        if (p.gamma) {
            float4 gm = reinterpret_cast<const float4*>(p.gamma)[i4];
            v = float4{v.x * inv * gm.x, v.y * inv * gm.y, v.z * inv * gm.z, v.w * inv * gm.w};
        }
        Q4 r = q8x4(v, p.gamma ? 1.f : inv);
        q8[i4] = r.w;
        if (!(t & 7)) s8[i4 / 8] = r.sc;
    }
}
// vj_hy4_straight reduce_norm: its 12 WGs (each redundantly reducing the mixes, then one 256-element tile, a
// 12-WG rendezvous on the tile sums, then RMS + Q8 of its tile) replayed tile by tile in one WG, same order.
DEV void norm_ffn(const HcDesc& d, uint32_t m, uint32_t t) {
    const HcPre& p = d.pre;
    Input s(d.partials + uint64_t(m) * kHcPartStride * 4u);
    float v[9];
#pragma unroll
    for (unsigned k = 0; k < 9; ++k) v[k] = t < kHcMixWgsFfn ? s.f(k * kHcMixWgsFfn + t) : 0.f;
#pragma unroll
    for (unsigned k = 0; k < 9; ++k) {
        v[k] = sum64(v[k]);
        if (!(t & 63)) h_part[k * 4 + (t >> 6)] = v[k];
    }
    __syncthreads();
    if (t < 8) {
        float ss = h_part[32] + h_part[33] + h_part[34] + h_part[35];
        float inv = math::rms_inv(ss, 12288, p.hc_eps);
        float dd = h_part[t * 4] + h_part[t * 4 + 1] + h_part[t * 4 + 2] + h_part[t * 4 + 3];
        float mm = dd * inv + (p.mixb ? fp(p.mixb)[t] : 0.f);
        fp(p.mixes + uint64_t(m) * p.mixes_st)[t] = mm;
        if (t < 4) h_coeff[t] = math::sigmoid(mm * fp(p.red_scale)[0] + fp(p.red_bias)[t]) + p.red_eps;
    }
    __syncthreads();
    Input x(p.hc + uint64_t(m) * p.hc_st);
    // a(i) = sum_c x[c][i] * coeff[c]: recomputed (same ops, same value) instead of held for 12 tiles.
    auto reduce = [&](unsigned i) {
        float aa = 0;
#pragma unroll
        for (unsigned c = 0; c < 4; ++c) aa += x.f(c * 3072 + i) * h_coeff[c];
        return aa;
    };
    float total = 0;
#pragma nounroll
    for (unsigned w = 0; w < 12; ++w) {  // tile sums, added in tile order as the 12-WG rendezvous reader does
        const float aa = reduce(w * 256 + t);
        total += block_sum_f(aa * aa, t, h_bs);
    }
    float inv = rsqrtf(total / 3072.f + p.rms_eps);
    float* y = fp(p.y + uint64_t(m) * p.y_st);
    auto q8 = reinterpret_cast<int8_t*>(p.q8 + uint64_t(m) * p.q8_st);
    float* s8 = fp(p.s8 + uint64_t(m) * p.s8_st);
#pragma nounroll
    for (unsigned w = 0; w < 12; ++w) {
        unsigned i = w * 256 + t;
        float yy = reduce(i) * inv * (p.gamma ? fp(p.gamma)[i] : 1.f);
        if (p.y) y[i] = yy;
        float sc;
        q8[i] = int8_t(quant_code(yy, sc));
        if (!(i & 31)) s8[i >> 5] = sc;
    }
}
}  // namespace

extern "C" __global__ __launch_bounds__(256, 4) void vj_hy4b_hc(const HcDesc* __restrict__ desc, uint32_t M,
                                                                 uint32_t /*pos0*/, uint32_t* __restrict__ status) {
    using CK = __attribute__((address_space(4))) const HcDesc;
    const HcDesc& d = *reinterpret_cast<CK*>(reinterpret_cast<uint64_t>(desc));
    const uint32_t wg = blockIdx.x, t = threadIdx.x;
    const uint32_t pv = d.post.variant, qv = d.pre.variant;
    if (M == 0u || M > kMaxM || pv > kHcFfn || qv > kHcFfn || (pv == kHcNone && qv == kHcNone)) { refuse(status); return; }
    const uint32_t nP = pv ? M : 0u, nA = qv == kHcMla ? kHcMixWgsMla : qv == kHcFfn ? kHcMixWgsFfn : 0u;
    const uint32_t nB = qv ? M : 0u;
    uint32_t* sync = reinterpret_cast<uint32_t*>(d.sync);  // [0] P done, [1] A done, [2] B done
    if (wg < nP) {
        if (pv == kHcMla) post_mla(d.post, wg, t);
        else post_ffn(d.post, wg, t);
        if (nA) release_add(sync + 0, 1u);
        return;
    }
    if (wg < nP + nA) {
        if (nP) wait_ge(sync + 0, nP, status);
        if (qv == kHcMla) mix_mla(d, M, wg - nP, t);
        else mix_ffn(d, M, wg - nP, t);
        release_add(sync + 1, 1u);
        return;
    }
    if (wg < nP + nA + nB) {
        wait_ge(sync + 1, nA, status);
        if (qv == kHcMla) norm_mla(d, wg - nP - nA, t);
        else norm_ffn(d, wg - nP - nA, t);
        // The last B resets the counters: every P/A WG has arrived and every A/B wait has passed by now.
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        if (t == 0 && release_add_ret(sync + 2, 1u) == nB - 1u) {
            __hip_atomic_store(sync + 0, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(sync + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(sync + 2, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}
