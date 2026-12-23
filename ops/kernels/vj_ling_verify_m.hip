// SPDX-License-Identifier: AGPL-3.0-only
// M-token (M = 2..4) verify kernels of bailingmoe3 (Ling-3.2-Air) for gfx906, VEGAJET_LING_VERIFY=2..4.
//
// Each kernel runs one phase of the M = 1 straight-line path for M consecutive tokens and loads every weight once for
// all of them. The M = 1 arithmetic is kept expression for expression and reduction for reduction, so row m of every
// output holds the bits the M = 1 kernel produces for that token alone (CPU parity test; see also the note on FP
// contraction at pair_accum_m):
//
//   vj_ling_kda_pre_q8_m     M x vj_ling_kda_pre_q8      fold + RMSNorm + Q8_1 of M rows, then the six projections
//   vj_ling_kda_post_q8_m    M x vj_ling_kda_post_q8     quantize, attn_output, one AllReduce tile per work-group, residual
//   vj_ling_ffn_shexp_q8_m   M x vj_ling_ffn_pre_q8, shared-expert half (fold, Q8_1 export, gate / up)
//   vj_ling_router_m         M x vj_ling_ffn_pre_q8, router half (logits, fused top-8 of all M tokens)
//   vj_ling_ffn_post_q8_m    M x vj_ling_ffn_post_q8     SwiGLU, shared down, routed combine, AllReduce
//   vj_ling_kq_gu_q8_m_*     M x vj_ling_kq_gu_q8_*      over the union of the routed experts
//   vj_ling_kq_down_m_*      M x vj_ling_kq_down_*       over the union of the routed experts
//   vj_ling_ffn_post_kq_m_*  M x vj_ling_ffn_post_kq_*   kq_down_m + ffn_post_m in one launch (VJ_LING_FUSE_DOWN)
//
// The four dense phases have VEGAJET_DENSE_W4=1 twins (vj_ling_{kda_pre,kda_post,ffn_shexp,ffn_post}_w4_m and
// vj_ling_ffn_post_kq_w4_m_*) of the *_w4 kernels: the same bodies with the dense planes read as VJ_Q4_DOT8.
//
// The recurrence between kda_pre and kda_post needs no kernel here: vj_kda_recur_chunk_kernel already runs T = M tokens
// with the state held in registers and read once.
//
// vj_ling_ffn_pre_q8 is split in two because the router needs its activation in FP32: M = 4 stages 40 KiB of LDS there
// and 11.5 KiB in the shared-expert half. The halves share no written operand and run without a barrier between them.
//
// Weight loads use the default cache policy (non-temporal weight loads regressed the full model).
#if !defined(VJ_CPU_EMU)
#include <hip/hip_runtime.h>
#endif

#define VJ_LING_HELPERS_ONLY 1
#include "vj_ling_straight.hip"   // fused_router_top8, release_agent / arrive_agent, gemv helpers, ar::
#include "vj_ling_kq_moe.hip"     // K-quant block decoders

#include "vj_ling_verify_abi.hpp"
#include "vj_ling_w4.hiph"          // VJ_Q4_DOT8 activation staging
// The M = 1 W4 MLA helpers (address-space-qualified global accessors, FP16 latent word decode); only the four
// helper-include body, not its M = 1 entry points (which live in vj_ling_mla_w4.hsaco).
#define VJ_LING_MLA_HELPERS_ONLY 1
#include "vj_ling_mla_w4.hip"
#undef VJ_LING_MLA_HELPERS_ONLY

#if defined(__HIP_DEVICE_COMPILE__)
#define VJ_VERIFY_VGPR __attribute__((amdgpu_num_vgpr(48)))
#else
#define VJ_VERIFY_VGPR
#endif

// Instantiates the statement with a compile-time token count `TM`, so the per-token accumulators are plain registers.
#define VJ_WITH_M(M, ...)                                         \
    do {                                                          \
        if ((M) == 2u) { constexpr uint32_t TM = 2u; __VA_ARGS__; }      \
        else if ((M) == 3u) { constexpr uint32_t TM = 3u; __VA_ARGS__; } \
        else { constexpr uint32_t TM = 4u; __VA_ARGS__; }      \
    } while (0)

// Opaque copy of a lane-derived value: addresses computed from it are rebuilt where they are used instead of being
// hoisted out of the loop and kept live across it (which costs a spill at 48 VGPRs).
#if defined(VJ_CPU_EMU)
#define VJ_OPAQUE(x) ((void)0)
#define VJ_OPAQUE_S(x) ((void)0)
#define VJ_AFTER(x, dep) ((void)0)
#else
#define VJ_OPAQUE(x) asm volatile("" : "+v"(x))
#define VJ_OPAQUE_S(x) asm volatile("" : "+s"(x))   // the same for a uniform value
#define VJ_AFTER(x, dep) asm volatile("" : "+v"(x) : "v"(dep))   // x may be used only once dep is computed
#endif

namespace vjling {
namespace straight {

// One result per token. Named members, not an array: an indexed array is promoted to LDS (16 B x 1024 threads).
struct Y4 { float y0, y1, y2, y3; };
template <uint32_t I> VJ_DEV float& at(Y4& y) {
    if constexpr (I == 0u) return y.y0;
    else if constexpr (I == 1u) return y.y1;
    else if constexpr (I == 2u) return y.y2;
    else return y.y3;
}
// f(index constant) for I = 0 .. TM - 1
#define VJ_TOKENS(TM, ...)                                                                   \
    do {                                                                                     \
        { constexpr uint32_t m = 0u; __VA_ARGS__ }                                           \
        { constexpr uint32_t m = 1u; __VA_ARGS__ }                                           \
        if constexpr ((TM) > 2u) { constexpr uint32_t m = 2u; __VA_ARGS__ }                  \
        if constexpr ((TM) > 3u) { constexpr uint32_t m = 3u; __VA_ARGS__ }                  \
    } while (0)

// gemv_q8_row for TM activations: one load of the weight block and its scale, TM dot products.
// xq4 holds the codes of token m from uint4 index m * qst / 16 on, xs its scales from m * sst on. Seq inserts an
// optimisation barrier between token blocks so the fused ffn_pre kernel keeps its register count within 48 VGPRs.
template <uint32_t TM, bool Seq = false>
VJ_DEV void gemm_q8_row(const int8_t* __restrict__ wr, const uint16_t* __restrict__ wdr, const uint4* xq4,
                        const float* xs, uint32_t qst, uint32_t sst, uint32_t ns, uint32_t sub, Y4& y) {
    const int8_t* xq = reinterpret_cast<const int8_t*>(xq4);
    y = Y4{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (uint32_t b_ = sub; b_ < ns; b_ += 32u) {
        uint32_t b = b_;
        VJ_OPAQUE(b);
        uint32_t w0x, w0y, w0z, w0w, w1x, w1y, w1z, w1w;
        load16(wr + (b << 5), w0x, w0y, w0z, w0w);
        load16(wr + (b << 5) + 16u, w1x, w1y, w1z, w1w);
        const float ws = f16_to_f32(wdr[b]);
        VJ_TOKENS(TM, {
            if constexpr (Seq && m != 0u) asm volatile("" ::: "memory");
            uint32_t x0x, x0y, x0z, x0w, x1x, x1y, x1z, x1w;
            load16lds(xq + m * qst + (b << 5), x0x, x0y, x0z, x0w);
            load16lds(xq + m * qst + (b << 5) + 16u, x1x, x1y, x1z, x1w);
            int32_t d = dot4(w0x, x0x);
            d = dot4(w0y, x0y, d);
            d = dot4(w0z, x0z, d);
            d = dot4(w0w, x0w, d);
            d = dot4(w1x, x1x, d);
            d = dot4(w1y, x1y, d);
            d = dot4(w1z, x1z, d);
            d = dot4(w1w, x1w, d);
            at<m>(y) = fmaf(static_cast<float>(d), ws * xs[m * sst + b], at<m>(y));
        });
    }
    VJ_TOKENS(TM, { at<m>(y) = half_sum32(at<m>(y)); });
}

// gemv_q4_row_soa for TM activations: one load of the 16 B nibble block and its scale, TM XOR-8 dot products.
// C = the widest row: token m's codes are the words [m * C / 4, +C / 4) of sq in the SoA layout of store_q_soa, its
// scales and 8 * sum(x) terms start at m * C / 32.
template <uint32_t TM, uint32_t C>
VJ_DEV void gemm_w4_row(const uint8_t* __restrict__ wr, const uint16_t* __restrict__ wdr, const uint32_t* sq,
                        const float* xs, const int32_t* sx8, uint32_t ns, uint32_t sub, Y4& y) {
    constexpr uint32_t NB = C / 32u;
    y = Y4{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (uint32_t b_ = sub; b_ < ns; b_ += 32u) {
        uint32_t b = b_;
        VJ_OPAQUE(b);
        uint32_t w0, w1, w2, w3;
        load16(wr + (static_cast<uint64_t>(b) << 4), w0, w1, w2, w3);
        const float ws = f16_to_f32(wdr[b]);
        VJ_TOKENS(TM, {
            const uint32_t* q = sq + m * (C / 4u) + b;
            int32_t d = w4_word_dot_pre(w0, q[0], q[NB], 0);
            d = w4_word_dot_pre(w1, q[2u * NB], q[3u * NB], d);
            d = w4_word_dot_pre(w2, q[4u * NB], q[5u * NB], d);
            d = w4_word_dot_pre(w3, q[6u * NB], q[7u * NB], d);
            d -= sx8[m * NB + b];
            at<m>(y) = fmaf(static_cast<float>(d), ws * xs[m * NB + b], at<m>(y));
        });
    }
    VJ_TOKENS(TM, { at<m>(y) = half_sum32(at<m>(y)); });
}

// The two dense weight formats. C = the widest activation of the kernel; both stagings take C bytes of codes per token
// (Q8: linear int8, W4: the dword columns of store_q_soa), so the LDS arrays are declared alike. sx8 is W4 only.
// Row r of a dense plane against TM staged activations.
template <bool W4, uint32_t TM, uint32_t C, bool Seq = false>
VJ_DEV void dense_row(const int8_t* w, const uint16_t* ws, uint32_t r, uint32_t cols, const uint4* s_q, const float* s_sc,
                      const int32_t* sx8, uint32_t nb, uint32_t sub, Y4& y) {
    if constexpr (W4)
        gemm_w4_row<TM, C>(reinterpret_cast<const uint8_t*>(w) + static_cast<uint64_t>(r) * (cols >> 1),
                           ws + static_cast<uint64_t>(r) * nb, reinterpret_cast<const uint32_t*>(s_q), s_sc, sx8, nb, sub, y);
    else
        gemm_q8_row<TM, Seq>(w + static_cast<uint64_t>(r) * cols, ws + static_cast<uint64_t>(r) * nb, s_q, s_sc, C, C / 32u, nb,
                             sub, y);
}
// quant_block() / q8_block_soa() of element c (block b, lane sub) of token m.
template <bool W4, uint32_t C>
VJ_DEV void dense_quant(float v, uint32_t c, uint32_t cols, float scale_mul, uint32_t sub, uint32_t b, uint32_t m,
                        uint4* s_q, float* s_sc, int32_t* sx8) {
    if constexpr (W4)
        q8_block_soa<C / 32u>(v, c, cols, scale_mul, sub, b, reinterpret_cast<uint32_t*>(s_q) + m * (C / 4u),
                              s_sc + m * (C / 32u), sx8 + m * (C / 32u));
    else
        quant_block(v, c, cols, scale_mul, sub, reinterpret_cast<int8_t*>(s_q) + m * C, s_sc + m * (C / 32u), b);
}

// The token lane of this thread: uniform in a wave, kept in an SGPR.
VJ_DEV uint32_t token_lane(uint32_t tid) { return __builtin_amdgcn_readfirstlane(tid >> 8); }

// Stages 1 and 2 of vj_ling_kda_pre_q8 / vj_ling_ffn_pre_q8 for token m = tid >> 8: fold, sum of squares, Q8_1.
// s_red: [M][4] wave partials. Ends with the codes in LDS but without the closing barrier.
template <bool W4>
VJ_DEV void stage_q8_m(const float* delta, const float* hidden, const float* norm_w, uint32_t d, float eps, uint32_t M,
                       uint32_t tid, uint4* s_q, float* s_sc, int32_t* s_sx, float* s_red) {
    const uint32_t m = token_lane(tid), t = tid & 255u, lane = tid & 63u, sub = tid & 31u;
    if (m < M) {
        const float* dl = delta ? delta + m * d : nullptr;
        const float* h = hidden + m * d;
        float ss = 0.0f;
        for (uint32_t i = t; i < d; i += kThreads) {
            const float v = dl ? (dl[i] + h[i]) : h[i];
            ss = fmaf(v, v, ss);
        }
        ss = wave_sum64(ss);
        if (lane == 0u) s_red[m * 4u + (t >> 6)] = ss;
    }
    __syncthreads();
    if (m < M) {
        const float* dl = delta ? delta + m * d : nullptr;
        const float* h = hidden + m * d;
        const float* r = s_red + m * 4u;
        const float inv = rsqrtf((r[0] + r[1] + r[2] + r[3]) / static_cast<float>(d) + eps);
        const float scale_mul = norm_w ? 1.0f : inv;
        for (uint32_t b = t >> 5; b < (d >> 5); b += 8u) {
            const uint32_t c = (b << 5) + sub;             // d is a multiple of 32: every lane is in range
            float v = dl ? (dl[c] + h[c]) : h[c];
            if (norm_w) v = v * inv * norm_w[c];
            dense_quant<W4, kMaxD>(v, c, d, scale_mul, sub, b, m, s_q, s_sc, s_sx);
        }
    }
}

// hout[m] = delta[m] + hidden[m] (one work-group publishes the fold; hout aliases neither input).
VJ_DEV void publish_fold(const float* delta, const float* hidden, float* hout, uint32_t d, uint32_t M, uint32_t tid) {
    const uint32_t m = token_lane(tid);
    if (m >= M) return;
    for (uint32_t i = tid & 255u; i < d; i += kThreads) hout[m * d + i] = delta[m * d + i] + hidden[m * d + i];
}

// ---------------------------------------------------------------------------------------------------------
// 1. KDA pre-projection. The 32-row blocks of the six projections form one list; work-group w owns blocks w, w + nwg, ...
// ---------------------------------------------------------------------------------------------------------
template <bool W4>
VJ_DEV void kda_pre_m_body(const KdaPreMArgs& k) {
    __shared__ uint4 s_q[kVerifyMaxM * kMaxD / 16u];
    __shared__ float s_sc[kVerifyMaxM * (kMaxD / 32u)];
    __shared__ int32_t s_sx[kVerifyMaxM * (kMaxD / 32u)];
    __shared__ float s_red[kVerifyMaxM * 4u];
    const KdaPreArgs& a = k.p;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x, sub = tid & 31u;
    const uint32_t d = a.d, nb = d >> 5;

    stage_q8_m<W4>(a.delta, a.hidden, a.norm_w, d, a.eps, k.M, tid, s_q, s_sc, s_sx, s_red);
    if (a.delta && a.hout && wg == 0u) publish_fold(a.delta, a.hidden, a.hout, d, k.M, tid);
    __syncthreads();

    uint32_t first = 0;                                    // list index of projection c's first block
#pragma unroll 1
    for (uint32_t c = 0; c < kProjCount; ++c) {
        const uint32_t blocks = (a.rows[c] + kVerifyRowsPerWg - 1u) / kVerifyRowsPerWg;
        // smallest block of this projection that is congruent to wg
        const uint32_t skip = first > wg ? (first - wg + nwg - 1u) / nwg * nwg : 0u;
        for (uint32_t g = wg + skip; g < first + blocks; g += nwg) {
            const uint32_t r = (g - first) * kVerifyRowsPerWg + (tid >> 5);
            if (r < a.rows[c]) {
                Y4 y;
                VJ_WITH_M(k.M, {
                    dense_row<W4, TM, kMaxD>(a.wq[c], a.ws[c], r, d, s_q, s_sc, s_sx, nb, sub, y);
                    if (sub == 0u)
                        VJ_TOKENS(TM, { a.y[c][m * k.y_stride[c] + r] = at<m>(y); });
                });
            }
        }
        first += blocks;
    }
}

// Direct register-to-BAR0 FP16-wire push (the proven vj_ling_kq_moe.hip fast path): a finished even/odd row pair is
// written straight from the combining registers into every card's receive slot instead of going through the partial
// global store -> barrier -> push_tile() reload.  The predicate is uniform per work-group: token m's rows start at
// m * d.rows, so M > 1 needs an even row count; every other geometry keeps the generic push_tile() path.
VJ_DEV bool direct_push_m(const vegajet::vmar::ArTileDesc& d, uint32_t r0, uint32_t r1, uint32_t M) {
    return ((d.reserved[0] & ar::kArFlagFp16Wire) != 0u) && (d.n == 3u) &&
           ((r0 & 1u) == 0u) && ((r1 & 1u) == 0u) &&
           ((ar::row_stride(d) & 1u) == 0u) &&
           (M <= 1u || (d.rows & 1u) == 0u);
}
VJ_DEV void push_pair_m(const vegajet::vmar::ArTileDesc& d, uint32_t row_even, float v0, float v1) {
    const uint32_t half = ar::row_stride(d) >> 1;
    const uint64_t word = static_cast<uint64_t>(d.epoch & 1u) * d.n * half +
                          static_cast<uint64_t>(d.me) * half + (row_even >> 1);
    const uint32_t w = static_cast<uint32_t>(ar::f32_to_f16(v0)) |
                       (static_cast<uint32_t>(ar::f32_to_f16(v1)) << 16);
    const uint64_t o = 4ull * word;
    ar::store4(d.peer_rx[0] + o, w);
    ar::store4(d.peer_rx[1] + o, w);
    ar::store4(d.peer_rx[2] + o, w);
}

// Push, flag, wait and reduce tile `wg` of all M tokens: one flag and one wait for the whole tile. Token m is moved by
// threads [256 m, +256). `resid`: as in ar::reduce_tile. Returns after the reduced rows were stored.
// `dp` (direct_push_m): the payload was already pushed from the combining registers during the row loop, so only the
// every-wave store drain and the work-group barrier before the flag store remain; the generic path keeps push_tile().
VJ_DEV void all_reduce_m(const vegajet::vmar::ArTileDesc& d, uint32_t* status, uint32_t M, uint32_t wg, uint32_t tid, float* resid,
                         uint32_t* s_ok, bool dp = false) {
    const uint32_t m = token_lane(tid), t = tid & 255u;
    if (!dp && m < M) ar::push_tile(d, wg, t, kThreads, m * d.rows);
    ar::handoff_drain();
    __syncthreads();
    if (tid == 0u) {
        ar::post_flags(d, wg);
        *s_ok = ar::wait_tile(d, wg) ? 1u : 0u;
    }
    __syncthreads();
    if (!*s_ok) {   // a timed-out peer is an IO error (status bit 1), never a valid row
        if (tid == 0u && status) atomicOr(status, 2u);
        return;
    }
    if (m < M) ar::reduce_tile(d, wg, t, kThreads, resid, m * d.rows);
}

// ---------------------------------------------------------------------------------------------------------
// 2. KDA post-projection + AllReduce + residual add. One work-group per AllReduce tile.
// ---------------------------------------------------------------------------------------------------------
template <bool W4>
VJ_DEV void kda_post_m_body(const KdaPostMArgs& k) {
    __shared__ uint4 s_q[kVerifyMaxM * kMaxInner / 16u];
    __shared__ float s_sc[kVerifyMaxM * (kMaxInner / 32u)];
    __shared__ int32_t s_sx[kVerifyMaxM * (kMaxInner / 32u)];
    __shared__ uint32_t s_ok;
    const KdaPostArgs& a = k.p;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, sub = tid & 31u;
    const uint32_t r0 = wg * a.ar.tile_rows;
    if (r0 >= a.rows) return;                              // uniform per work-group
    const uint32_t r1 = (r0 + a.ar.tile_rows < a.rows) ? (r0 + a.ar.tile_rows) : a.rows;
    const uint32_t n = a.k, nb = n >> 5;

    const uint32_t m = token_lane(tid);
    if (m < k.M)
        for (uint32_t b = (tid & 255u) >> 5; b < nb; b += 8u) {
            const uint32_t c = (b << 5) + sub;
            if constexpr (W4)
                q8_div_soa<kMaxNbInner>(a.y[m * n + c], c, n, sub, b, reinterpret_cast<uint32_t*>(s_q) + m * (kMaxInner / 4u),
                                        s_sc + m * kMaxNbInner, s_sx + m * kMaxNbInner);
            else
                quant_div(a.y[m * n + c], c, n, sub, reinterpret_cast<int8_t*>(s_q) + m * kMaxInner,
                          s_sc + m * (kMaxInner / 32u), b);
        }
    __syncthreads();

    for (uint32_t r = r0 + (tid >> 5); r < r1; r += kVerifyRowsPerWg) {
        Y4 y;
        VJ_WITH_M(k.M, {
            dense_row<W4, TM, kMaxInner>(a.w, a.ws, r, n, s_q, s_sc, s_sx, nb, sub, y);
            if (sub == 0u)
                VJ_TOKENS(TM, { ar::stg_f32(a.partial, m * a.rows + r, at<m>(y)); });
        });
    }
    ar::handoff_drain();                                   // push_tile reads `partial` back from L2 in other waves
    __syncthreads();
    all_reduce_m(a.ar, a.status, k.M, wg, tid, a.hidden, &s_ok);
}

// ---------------------------------------------------------------------------------------------------------
// 3a. FFN pre, shared-expert half: hout, the Q8_1 pair the routed experts read, gate and up.
// ---------------------------------------------------------------------------------------------------------
template <bool W4, bool Seq = false>
VJ_DEV void ffn_shexp_m_at(const FfnPreMArgs& k, uint32_t wg, uint32_t nwg) {
    __shared__ uint4 s_q[kVerifyMaxM * kMaxD / 16u];
    __shared__ float s_sc[kVerifyMaxM * (kMaxD / 32u)];
    __shared__ int32_t s_sx[kVerifyMaxM * (kMaxD / 32u)];
    __shared__ float s_red[kVerifyMaxM * 4u];
    const FfnPreArgs& a = k.p;
    const uint32_t tid = threadIdx.x, sub = tid & 31u;
    const uint32_t d = a.d, nb = d >> 5;

    stage_q8_m<W4>(a.delta, a.hidden, a.norm_w, d, a.eps, k.M, tid, s_q, s_sc, s_sx, s_red);
    if (a.delta && a.hout && wg == 0u) publish_fold(a.delta, a.hidden, a.hout, d, k.M, tid);
    __syncthreads();

    if (wg == 0u && a.fn_q) {                              // single writer, 16 B of codes per thread
        const uint32_t m = token_lane(tid), t = tid & 255u;
        if (m < k.M) {
            uint4* q = reinterpret_cast<uint4*>(a.fn_q + m * d);
            if constexpr (W4) {                            // back from the dword columns to the linear codes, 8 B at a time
                const uint32_t* sq = reinterpret_cast<const uint32_t*>(s_q) + m * (kMaxD / 4u);
                for (uint32_t i = t; i < (d >> 3); i += kThreads) {
                    const uint32_t col = 2u * (i & 3u) * kMaxNbD + (i >> 2);
                    const uint32_t e = sq[col], o = sq[kMaxNbD + col];   // bytes 0 2 4 6 and 1 3 5 7
                    reinterpret_cast<uint2*>(q)[i] =
                        make_uint2((e & 0xffu) | ((o & 0xffu) << 8) | ((e & 0xff00u) << 8) | ((o & 0xff00u) << 16),
                                   ((e >> 16) & 0xffu) | ((o >> 8) & 0xff00u) | ((e >> 8) & 0xff0000u) | (o & 0xff000000u));
                }
            } else {
                for (uint32_t i = t; i < (d >> 4); i += kThreads) q[i] = s_q[m * (kMaxD / 16u) + i];
            }
            if (t < nb) a.fn_sc[m * nb + t] = s_sc[m * (kMaxD / 32u) + t];
        }
    }
    const uint32_t bg = (a.grows + kVerifyRowsPerWg - 1u) / kVerifyRowsPerWg;
    const uint32_t bu = (a.urows + kVerifyRowsPerWg - 1u) / kVerifyRowsPerWg;
    for (uint32_t g = wg; g < bg + bu; g += nwg) {
        const bool up = g >= bg;                           // uniform: a block lies in one plane
        const uint32_t r = (up ? g - bg : g) * kVerifyRowsPerWg + (tid >> 5);
        const uint32_t rows = up ? a.urows : a.grows;
        if (r < rows) {
            const int8_t* w = up ? a.uw : a.gw;
            const uint16_t* ws = up ? a.us : a.gs;
            float* out = up ? a.uy : a.gy;
            Y4 y;
            VJ_WITH_M(k.M, {
                dense_row<W4, TM, kMaxD, Seq>(w, ws, r, d, s_q, s_sc, s_sx, nb, sub, y);
                if (sub == 0u)
                    VJ_TOKENS(TM, { out[m * rows + r] = at<m>(y); });
            });
        }
    }
}

template <bool W4>
VJ_DEV void ffn_shexp_m_body(const FfnPreMArgs& k) { ffn_shexp_m_at<W4, false>(k, blockIdx.x, gridDim.x); }

// ---------------------------------------------------------------------------------------------------------
// 3b. FFN pre, router half: FP32 normalised rows, M x rrows logits, and (ids != null) the fused top-8.
// ---------------------------------------------------------------------------------------------------------
template <uint32_t TM>
VJ_DEV void router_row_bf16_m(const uint8_t* __restrict__ wb, const float4* x4, uint32_t d, uint32_t lane,
                              Y4& y) {
    const uint32_t n8 = d >> 3;
    y = Y4{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (uint32_t c_ = lane; c_ < n8; c_ += 64u) {
        uint32_t c = c_;
        VJ_OPAQUE(c);
        uint32_t px, py, pz, pw;
        load16(wb + (static_cast<uint64_t>(c) << 4), px, py, pz, pw);
        VJ_TOKENS(TM, {
            const float4 x0 = x4[m * (kMaxD / 4u) + c * 2u];
            const float4 x1 = x4[m * (kMaxD / 4u) + c * 2u + 1u];
            float s = at<m>(y);
            s = fmaf(__uint_as_float(px << 16), x0.x, s);
            s = fmaf(__uint_as_float(px & 0xffff0000u), x0.y, s);
            s = fmaf(__uint_as_float(py << 16), x0.z, s);
            s = fmaf(__uint_as_float(py & 0xffff0000u), x0.w, s);
            s = fmaf(__uint_as_float(pz << 16), x1.x, s);
            s = fmaf(__uint_as_float(pz & 0xffff0000u), x1.y, s);
            s = fmaf(__uint_as_float(pw << 16), x1.z, s);
            at<m>(y) = fmaf(__uint_as_float(pw & 0xffff0000u), x1.w, s);
            if constexpr (m == 1u) VJ_AFTER(c, at<m>(y));   // at most two activation rows in registers
        });
    }
    VJ_TOKENS(TM, { at<m>(y) = wave_sum64(at<m>(y)); });
}

template <uint32_t TM>
VJ_DEV void router_row_f32_m(const float* __restrict__ wr, const float* x, uint32_t d, uint32_t lane,
                             Y4& y) {
    const float2* w2 = reinterpret_cast<const float2*>(wr);
    const uint32_t n2 = d >> 1;
    y = Y4{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (uint32_t c = lane; c < n2; c += 64u) {
        const float2 wv = w2[c];
        VJ_TOKENS(TM, {
            const float2 xv = reinterpret_cast<const float2*>(x + m * kMaxD)[c];
            at<m>(y) = fmaf(wv.x, xv.x, at<m>(y));
            at<m>(y) = fmaf(wv.y, xv.y, at<m>(y));
        });
    }
    VJ_TOKENS(TM, { at<m>(y) = wave_sum64(at<m>(y)); });
}

VJ_DEV void router_m_at(const FfnPreMArgs& k, uint32_t wg, uint32_t nwg) {
    __shared__ float4   s_f4[kVerifyMaxM * kMaxD / 4u];    // [M][d] FP32
    __shared__ uint32_t s_last;
    __shared__ float    s_gscore[kVerifyMaxM * kRouterGroups];
    __shared__ float    s_cv[kVerifyMaxM * kRouterGroups * kRouterTopK];
    __shared__ uint32_t s_ci[kVerifyMaxM * kRouterGroups * kRouterTopK];
    __shared__ float    s_cp[kVerifyMaxM * kRouterGroups * kRouterTopK];
    const FfnPreArgs& a = k.p;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 63u, m = token_lane(tid), t = tid & 255u;
    const uint32_t d = a.d;
    float* s_f = reinterpret_cast<float*>(s_f4);
    float* xm = s_f + m * kMaxD;

    if (m < k.M)
        for (uint32_t i = t; i < d; i += kThreads)
            xm[i] = a.delta ? (a.delta[m * d + i] + a.hidden[m * d + i]) : a.hidden[m * d + i];
    __syncthreads();
    float inv = 0.0f;
    if (m < k.M) {                                         // RmsF32 order: every wave reduces the whole vector
        float ss = 0.0f;
        for (uint32_t i = lane; i < d; i += 64u) ss = fmaf(xm[i], xm[i], ss);
        inv = rsqrtf(wave_sum64(ss) / static_cast<float>(d) + a.eps);
    }
    __syncthreads();                                       // all reads of the raw vector are done
    if (m < k.M)
        for (uint32_t c = t; c < d; c += kThreads) {
            const float v = xm[c];
            xm[c] = a.norm_w ? (v * inv * a.norm_w[c]) : (v * inv);
        }
    __syncthreads();

    const uint32_t r = wg * kVerifyRouterRowsPerWg + __builtin_amdgcn_readfirstlane(tid >> 6);
    if (r < a.rrows) {
        Y4 y;
        VJ_WITH_M(k.M, {
            if (a.rbf16)
                router_row_bf16_m<TM>(reinterpret_cast<const uint8_t*>(a.rw) + static_cast<uint64_t>(r) * (d * 2u), s_f4,
                                      d, lane, y);
            else
                router_row_f32_m<TM>(reinterpret_cast<const float*>(a.rw) + static_cast<uint64_t>(r) * d, s_f, d, lane, y);
            if (lane == 0u)
                VJ_TOKENS(TM, { ar::stg_f32(a.logits, m * a.rrows + r, at<m>(y)); });
        });
    }
    if (!a.ids) return;

    // The last work-group to arrive routes every token (the hand-off of fused_router_top8): token lane m selects for
    // token m. Surplus lanes repeat the last token -- same inputs, same bits, same destination -- so that every wave
    // runs the same barriers.
    ar::handoff_drain();
    release_agent();
    __syncthreads();
    if (tid == 0u) s_last = (arrive_agent(a.rcount) == nwg - 1u) ? 1u : 0u;
    __syncthreads();
    if (!s_last) return;
    if (tid == 0u) reset_agent(a.rcount);
    const uint32_t tok = m < k.M ? m : k.M - 1u;
    FfnPreArgs f = a;
    f.logits = a.logits + tok * a.rrows;
    f.ids = a.ids + tok * kRouterTopK;
    f.wt = a.wt + tok * kRouterTopK;
    fused_router_top8(f, (tid >> 6) & 3u, lane, s_gscore + m * kRouterGroups, s_cv + m * kRouterGroups * kRouterTopK,
                      s_ci + m * kRouterGroups * kRouterTopK, s_cp + m * kRouterGroups * kRouterTopK,
                      s_f + m * kMaxD);
}

extern "C" __global__ void __launch_bounds__(kVerifyThreads, 1) VJ_VERIFY_VGPR
vj_ling_router_m(const FfnPreMArgs k) { router_m_at(k, blockIdx.x, gridDim.x); }

// 3c. Both halves of vj_ling_ffn_pre_q8 for M tokens in ONE launch. Work-group roles are a prefix of the grid:
// [0, router_wgs) run the router rows and the fused top-8; the rest are the shared-expert work-groups. Every value is
// computed by the same body as the two standalone kernels, so row m is bit-identical to the unfused two-launch form.
#define VJ_FFN_PRE_M(SUF, W4V)                                                                  \
    extern "C" __global__ void __launch_bounds__(kVerifyThreads, 1) VJ_VERIFY_VGPR               \
    vj_ling_ffn_pre_##SUF##_m(const FfnPreMArgs k) {                                             \
        const uint32_t rwgs = k.p.rrows ? (k.p.rrows + kVerifyRouterRowsPerWg - 1u) / kVerifyRouterRowsPerWg : 0u; \
        if (blockIdx.x < rwgs) router_m_at(k, blockIdx.x, rwgs);                                 \
        else ffn_shexp_m_at<W4V, true>(k, blockIdx.x - rwgs, gridDim.x - rwgs);                  \
    }
VJ_FFN_PRE_M(q8, false)
VJ_FFN_PRE_M(w4, true)
#undef VJ_FFN_PRE_M

// ---------------------------------------------------------------------------------------------------------
// 4. FFN post (MoE tail): SwiGLU -> Q8_1, shared down, routed combine, AllReduce. One work-group per tile.
// ---------------------------------------------------------------------------------------------------------
// Shared-expert SwiGLU (+ SiluClampPost) of every token -> Q8_1 in LDS. Ends without the closing barrier.
template <bool W4>
VJ_DEV void stage_swiglu_m(const FfnPostArgs& a, uint32_t M, uint32_t tid, uint4* s_q, float* s_sc, int32_t* s_sx) {
    const uint32_t m = token_lane(tid), sub = tid & 31u, inner = a.inner, nb = inner >> 5;
    const float L = a.clamp;
    if (m < M)
        for (uint32_t b = (tid & 255u) >> 5; b < nb; b += 8u) {
            const uint32_t c = (b << 5) + sub;
            const float g = a.gy[m * inner + c];
            float u = a.uy[m * inner + c];
            float act = g / (1.0f + __expf(-g));
            if (L != 0.0f) {
                act = fminf(act, L);
                u = fmaxf(-L, fminf(u, L));
            }
            dense_quant<W4, kMaxFfnInner>(act * u, c, inner, 1.0f, sub, b, m, s_q, s_sc, s_sx);
        }
}

// Lane j of a row finishes token j: MoeExpertCombine's chain, the shared expert first, then the routed ones ascending.
// `wt`: token j's weights [top_k], `ed`: its routed outputs for this row, `stride` floats from expert to expert.
VJ_DEV float combine_row(const Y4& y, uint32_t j, uint32_t top_k, const float* wt, const float* ed, uint64_t stride) {
    const float v0 = y.y0, v1 = y.y1, v2 = y.y2, v3 = y.y3;   // loads first: a select of addresses would index `y`
    float acc = j == 1u ? v1 : v0;
    acc = j == 2u ? v2 : acc;
    acc = j == 3u ? v3 : acc;
#pragma unroll 1
    for (uint32_t e = 0; e < top_k; ++e) acc = fmaf(wt[e], ed[static_cast<uint64_t>(e) * stride], acc);
    return acc;
}

template <bool W4>
VJ_DEV void ffn_post_m_body(const FfnPostMArgs& k) {
    __shared__ uint4 s_q[kVerifyMaxM * kMaxFfnInner / 16u];
    __shared__ float s_sc[kVerifyMaxM * (kMaxFfnInner / 32u)];
    __shared__ int32_t s_sx[kVerifyMaxM * (kMaxFfnInner / 32u)];
    __shared__ uint32_t s_ok;
    const FfnPostArgs& a = k.p;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, sub = tid & 31u;
    const uint32_t r0 = wg * a.ar.tile_rows;
    if (r0 >= a.rows) return;
    const uint32_t r1 = (r0 + a.ar.tile_rows < a.rows) ? (r0 + a.ar.tile_rows) : a.rows;
    const uint32_t inner = a.inner, nb = inner >> 5;

    stage_swiglu_m<W4>(a, k.M, tid, s_q, s_sc, s_sx);
    __syncthreads();

    for (uint32_t r = r0 + (tid >> 5); r < r1; r += kVerifyRowsPerWg) {
        Y4 y;
        VJ_WITH_M(k.M, {
            dense_row<W4, TM, kMaxFfnInner>(a.dw, a.ds, r, inner, s_q, s_sc, s_sx, nb, sub, y);
            if (sub < TM) ar::stg_f32(a.partial, sub * a.rows + r, combine_row(y, sub, a.ed && a.wt ? a.top_k : 0u, a.wt + sub * a.top_k,
                                        a.ed + static_cast<uint64_t>(sub * a.top_k) * a.rows + r, a.rows));
        });
    }
    ar::handoff_drain();
    __syncthreads();
    all_reduce_m(a.ar, a.status, k.M, wg, tid, nullptr, &s_ok);   // d.out is the block output
}

// ---------------------------------------------------------------------------------------------------------
// 2b. KDA recurrence (T = M snapshots) + post-projection + AllReduce + residual in ONE launch.
//
// One work-group per head runs four 256-thread row groups (j0 = 0, 32, 64, 96 of the head's 128 state rows), the same
// mapping and arithmetic as vj_kda_recur_chunk_kernel (and the M = 1 recur_post kernel): the per-token conv q/k/v,
// decay, beta, state update, raw o and state snapshots are computed in token order inside the work-group, while the
// 128 conv channels are carried in registers. The post phase keeps the M-token 1024-thread token lanes and weight
// reuse of vj_ling_kda_post_{q8,w4}_m; it waits for the head flags, forms y = ((o * inv_rms) * ssm_norm) * sigmoid(g)
// from the raw recurrence output exactly as the recurrence kernel's phase C does, quantizes all M rows and runs one
// AllReduce tile per work-group. Conv snapshots are written by the conv-shift work-groups (as in the M = 1 fused
// launch), after the head flags. Every output row is bit-identical to the T = M recurrence + kda_post_m split.
template <bool W4>
VJ_DEV void kda_recur_post_m_body(const KdaRecurPostMArgs& k) {
    // producer stage: four 256-thread row groups of one head
    __shared__ float4 s_fq[4][32], s_fk[4][32], s_dg[4][32];
    __shared__ float  s_v[4][32];
    __shared__ float  s_red[4][4];
    __shared__ float  s_beta[4];
    // consumer stage
    __shared__ uint4  s_o4[kMaxInner / 4u];
    __shared__ float  s_osq[kMaxRecurHeads * 16u];
    __shared__ float  s_inv[kMaxRecurHeads];
    __shared__ uint4  s_q[kVerifyMaxM * kMaxInner / 16u];
    __shared__ float  s_sc[kVerifyMaxM * (kMaxInner / 32u)];
    __shared__ int32_t s_sx[kVerifyMaxM * (kMaxInner / 32u)];
    __shared__ uint32_t s_ok;
    const KdaRecurPostArgs& a = k.rp;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, wave = tid >> 6, lane = tid & 63u;
    const uint32_t T = a.r.T, M = k.M;
    const uint32_t kk = a.post.k, nb = kk >> 5, heads = kk >> 7;
    const uint32_t epoch = a.post.ar.epoch;
    const uint32_t tiles = vegajet::vmar::ar_tiles(a.post.ar);
    const uint32_t base_wg = heads > tiles ? heads : tiles;
    const bool shift = wg >= base_wg;

    // ================ producers: one work-group per head ==================================================
    if (wg < heads) {
        const uint32_t h = wg, g0 = tid >> 8, lt0 = tid & 255u, sub0 = tid & 31u;
        const uint32_t j00 = g0 * 32u, l0 = lt0 & 127u, qk0 = lt0 >> 7, lhw0 = lt0 >> 5;
        const float* st_in = a.r.state_in + static_cast<uint64_t>(h) * (128u * 128u) +
                             static_cast<uint64_t>(j00 + lhw0) * 128u + 4u * sub0;
        float4 s[4];
#pragma unroll
        for (uint32_t m = 0; m < 4u; ++m) s[m] = *reinterpret_cast<const float4*>(st_in + m * 8u * 128u);

        // Conv windows carried across the token loop: q/k per channel of the 128-channel head, v for this row
        // group's 32 channels. The arithmetic is vj_kda_recur_chunk_kernel's phase A, per token.
        const uint32_t ch0 = h * 128u + l0;
        const float* ci0 = a.r.conv_in + static_cast<uint64_t>(qk0 * kk + ch0) * 3u;
        float c0 = ci0[0], c1 = ci0[1], c2 = ci0[2];
        const uint32_t chv0 = h * 128u + j00 + sub0;
        const float* civ0 = a.r.conv_in + static_cast<uint64_t>(2u * kk + chv0) * 3u;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
        if (lt0 >= 128u && lt0 < 160u) { v0 = civ0[0]; v1 = civ0[1]; v2 = civ0[2]; }

        const float eps_l2 = a.r.eps / 128.0f;
        const float inv_sqrt_n = 0.08838834764831845f;
#pragma unroll 1
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t tx = tid;                       // opaque: rebuild lane-derived addresses each token (no LICM hoist)
            VJ_OPAQUE(tx);
            const uint32_t sub_o = tx & 31u, g = tx >> 8, lt = tx & 255u;
            const uint32_t l = lt & 127u, lhw = lt >> 5, lwave = lt >> 6, qk = lt >> 7, j0 = g * 32u;
            const uint32_t ch = h * 128u + l, chv = h * 128u + j0 + sub_o;
            const float* prow = a.r.proj + static_cast<uint64_t>(t) * a.r.proj_stride;
            {
                const float x = prow[(qk ? a.r.off_k : a.r.off_q) + ch];
                const float4 w = reinterpret_cast<const float4*>(qk ? a.r.conv_wk : a.r.conv_wq)[ch];
                float acc = c0 * w.x;
                acc = fmaf(c1, w.y, acc);
                acc = fmaf(c2, w.z, acc);
                acc = fmaf(x, w.w, acc);
                const float y = vjling::silu_ref(acc);
                c0 = c1; c1 = c2; c2 = x;
                const float ss = vjling::wave_sum64(y * y);
                reinterpret_cast<float*>(qk ? s_fk[g] : s_fq[g])[l] = y;
                if ((tx & 63u) == 0u) s_red[g][lwave] = ss;
            }
            if (lt < 128u) {
                const uint32_t cd = h * 128u + lt;
                const float f = prow[a.r.off_f + cd] + a.r.dt_bias[cd];
                const float z = f * a.r.ssm_a[h];
                const float gv = vjling::sigmoid_ref(z) * a.r.gate_lower_bound;
                reinterpret_cast<float*>(s_dg[g])[lt] = expf(gv);
            } else if (lt < 160u) {
                const float x = prow[a.r.off_v + chv];
                const float4 wv = reinterpret_cast<const float4*>(a.r.conv_wv)[chv];
                float acc = v0 * wv.x;
                acc = fmaf(v1, wv.y, acc);
                acc = fmaf(v2, wv.z, acc);
                acc = fmaf(x, wv.w, acc);
                v0 = v1; v1 = v2; v2 = x;
                s_v[g][sub_o] = vjling::silu_ref(acc);
            } else if (lt == 160u) {
                s_beta[g] = vjling::sigmoid_ref(prow[a.r.off_beta + h]);
            }
            __syncthreads();

            const float inv_q = 1.0f / sqrtf((s_red[g][0] + s_red[g][1]) / 128.0f + eps_l2);
            const float inv_k = 1.0f / sqrtf((s_red[g][2] + s_red[g][3]) / 128.0f + eps_l2);
            const float beta = s_beta[g];
            {
                const float4 kr = s_fk[g][sub_o], dg = s_dg[g][sub_o];
                const float4 kn = make_float4(kr.x * inv_k * inv_sqrt_n, kr.y * inv_k * inv_sqrt_n,
                                              kr.z * inv_k * inv_sqrt_n, kr.w * inv_k * inv_sqrt_n);
#pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) {
                    float4 x = s[m];
                    x.x *= dg.x; x.y *= dg.y; x.z *= dg.z; x.w *= dg.w;
                    float p = x.x * kn.x;
                    p = fmaf(x.y, kn.y, p); p = fmaf(x.z, kn.z, p); p = fmaf(x.w, kn.w, p);
                    const float sk = vjling::half_sum32(p);
                    const float delta = (s_v[g][lhw + 8u * m] - sk) * beta;
                    x.x = fmaf(kn.x, delta, x.x); x.y = fmaf(kn.y, delta, x.y);
                    x.z = fmaf(kn.z, delta, x.z); x.w = fmaf(kn.w, delta, x.w);
                    s[m] = x;
                }
            }
            float ov = 0.0f;
            {
                const float4 qr = s_fq[g][sub_o];
                const float4 qn = make_float4(qr.x * inv_q * inv_sqrt_n, qr.y * inv_q * inv_sqrt_n,
                                              qr.z * inv_q * inv_sqrt_n, qr.w * inv_q * inv_sqrt_n);
#pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) {
                    const float4 x = s[m];
                    float po = x.x * qn.x;
                    po = fmaf(x.y, qn.y, po); po = fmaf(x.z, qn.z, po); po = fmaf(x.w, qn.w, po);
                    const float om = vjling::half_sum32(po) * inv_sqrt_n;
                    ov = (sub_o == m) ? om : ov;
                }
            }
            if (sub_o < 4u)
                ar::stg_f32(a.r.out + static_cast<uint64_t>(t) * a.r.out_stride,
                            h * 128u + j0 + lhw + 8u * sub_o, ov);
            const uint32_t slot = T - 1u - t;
            if (slot < a.r.n_snap) {
                float* st_out = a.r.state_out + static_cast<uint64_t>(slot) * a.r.state_slot_stride +
                                static_cast<uint64_t>(h) * (128u * 128u) +
                                static_cast<uint64_t>(j0 + lhw) * 128u + 4u * sub_o;
#pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) *reinterpret_cast<float4*>(st_out + m * 8u * 128u) = s[m];
            }
            __syncthreads();
        }
        ar::handoff_drain();
        __syncthreads();
        if (lt0 == 0u) ar::handoff_publish(a.sync + (h * 4u + g0), epoch);
    }

    // ================ consumers / conv shift ==============================================================
    if (!shift && wg >= tiles) return;
    if (wave == 0u) {
        const bool ok = lane < a.n_prod ? ar::handoff_wait(a.sync + lane, epoch, a.post.status) : true;
        const float miss = vjling::wave_sum64(ok ? 0.0f : 1.0f);
        ar::handoff_acquire();
        if (lane == 0u) s_ok = miss == 0.0f ? 1u : 0u;
    }
    __syncthreads();
    if (!s_ok) {
        if (tid == 0u) ar::ar_note_site(a.post.status, vegajet::vmar::kSiteGridBarrier, wg, epoch);
        return;
    }

    if (shift) {
        const uint32_t row = (wg - base_wg) * kVerifyThreads + tid;
        if (row < 3u * kk) {
            const uint32_t qkv = row / kk, ch = row - qkv * kk;
            const float* ci = a.r.conv_in + static_cast<uint64_t>(row) * 3u;
            float c0 = ci[0], c1 = ci[1], c2 = ci[2];
#pragma unroll 1
            for (uint32_t t = 0; t < T; ++t) {
                const float* prow = a.r.proj + static_cast<uint64_t>(t) * a.r.proj_stride;
                const float x = prow[(qkv == 0u ? a.r.off_q : qkv == 1u ? a.r.off_k : a.r.off_v) + ch];
                c0 = c1; c1 = c2; c2 = x;
                const uint32_t slot = T - 1u - t;
                if (slot < a.r.n_snap) {
                    float* co = a.r.conv_out + static_cast<uint64_t>(slot) * a.r.conv_slot_stride +
                                static_cast<uint64_t>(row) * 3u;
                    co[0] = c0; co[1] = c1; co[2] = c2;
                }
            }
        }
        return;
    }
    if (wg >= tiles) return;

    // ---- y for every token: raw o -> ((o * inv_rms) * ssm_norm) * sigmoid(g) -> Q8_1 staging ------------------
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t i = tid; i < (kk >> 2); i += kVerifyThreads) {
            uint32_t o0, o1, o2, o3;
            ar::load16(reinterpret_cast<uint64_t>(a.r.out) + static_cast<uint64_t>(m) * a.r.out_stride * 4u + 16ull * i,
                       o0, o1, o2, o3);
            s_o4[i] = make_uint4(o0, o1, o2, o3);
        }
        __syncthreads();
        const float* s_o = reinterpret_cast<const float*>(s_o4);
        if (tid < heads * 16u) {
            const float* oh = s_o + (tid >> 4) * 128u;
            const uint32_t r = 2u * (tid & 15u);
            const float s0 = kda_row_sq(oh, r), s1 = kda_row_sq(oh, r + 1u);
            s_osq[tid] = s0 + s1;
        }
        __syncthreads();
        if (tid < heads) {
            float tot = 0.0f;
#pragma unroll 1
            for (uint32_t w = 0; w < 16u; ++w) tot += s_osq[tid * 16u + w];
            s_inv[tid] = 1.0f / sqrtf(tot / 128.0f + a.r.eps);
        }
        __syncthreads();
        const float* prow = a.r.proj + static_cast<uint64_t>(m) * a.r.proj_stride;
        for (uint32_t b = tid >> 5; b < nb; b += 32u) {
            const uint32_t c = (b << 5) + sub;
            const float og = vjling::sigmoid_ref(prow[a.r.off_g + c]);
            const float v = ((s_o[c] * s_inv[c >> 7]) * a.r.norm_w[c & 127u]) * og;
            if constexpr (W4)
                q8_div_soa<kMaxNbInner>(v, c, kk, sub, b, reinterpret_cast<uint32_t*>(s_q) + m * (kMaxInner / 4u),
                                        s_sc + m * kMaxNbInner, s_sx + m * kMaxNbInner);
            else
                quant_div(v, c, kk, sub, reinterpret_cast<int8_t*>(s_q) + m * kMaxInner,
                          s_sc + m * (kMaxInner / 32u), b);
        }
        __syncthreads();
    }

    const uint32_t r0 = wg * a.post.ar.tile_rows;
    const uint32_t r1 = (r0 + a.post.ar.tile_rows < a.post.rows) ? (r0 + a.post.ar.tile_rows) : a.post.rows;
    const bool dp = direct_push_m(a.post.ar, r0, r1, M);
    for (uint32_t r = r0 + (tid >> 5); r < r1; r += kVerifyRowsPerWg) {
        Y4 y;
        VJ_WITH_M(M, {
            dense_row<W4, TM, kMaxInner>(a.post.w, a.post.ws, r, kk, s_q, s_sc, s_sx, nb, sub, y);
            if (sub == 0u)
                VJ_TOKENS(TM, {
                    const float v = at<m>(y);
                    ar::stg_f32(a.post.partial, m * a.post.rows + r, v);
                    if (dp) {
                        // Lower (even-row) half-wave lane 0 exchanges with the upper (odd-row) half-wave lane 32.
                        const float odd = __shfl_xor(v, 32, 64);
                        if ((tid & 32u) == 0u)
                            push_pair_m(a.post.ar, m * a.post.rows + r, v, odd);
                    }
                });
        });
    }
    if (!dp) {
        ar::handoff_drain();
        __syncthreads();
    }
    all_reduce_m(a.post.ar, a.post.status, M, wg, tid, a.post.hidden, &s_ok, dp);
}

#define VJ_KDA_RP_M(SUF, W4V)                                                                   \
    extern "C" __global__ void __launch_bounds__(kVerifyThreads, 1) VJ_VERIFY_VGPR               \
    vj_ling_kda_recur_post_##SUF##_m(const KdaRecurPostMArgs k) { kda_recur_post_m_body<W4V>(k); }
VJ_KDA_RP_M(q8, false)
VJ_KDA_RP_M(w4, true)
#undef VJ_KDA_RP_M

// ---- entry points of the dense phases: Q8 planes and, under VEGAJET_DENSE_W4=1, VJ_Q4_DOT8 planes --------------------
#define VJ_DENSE_M(phase, Args)                                                                  \
    extern "C" __global__ void __launch_bounds__(kVerifyThreads, 1) VJ_VERIFY_VGPR               \
    vj_ling_##phase##_q8_m(const Args k) { phase##_m_body<false>(k); }                           \
    extern "C" __global__ void __launch_bounds__(kVerifyThreads, 1) VJ_VERIFY_VGPR               \
    vj_ling_##phase##_w4_m(const Args k) { phase##_m_body<true>(k); }
VJ_DENSE_M(kda_pre, KdaPreMArgs)
VJ_DENSE_M(kda_post, KdaPostMArgs)
VJ_DENSE_M(ffn_shexp, FfnPreMArgs)
VJ_DENSE_M(ffn_post, FfnPostMArgs)
#undef VJ_DENSE_M

// ---------------------------------------------------------------------------------------------------------
// 4b. Straight-line W4 MLA phases for M = 2..4 tokens (VJ_LING_W4_MLA_STRAIGHT + VEGAJET_LING_VERIFY).
// The M = 1 kernels of vj_ling_mla_w4.hip read the same weights and do the same arithmetic; here the dense
// projections read each VJ_Q4_DOT8 row once for all M tokens (gemm_w4_row's layout, as in kda_pre_w4_m); phase B
// writes the KV cache for pos .. pos+M-1 and runs MlaAbsorb (FP16 attn_k_b) once per row for all M tokens; phase C
// runs each token's causal attention over positions 0 .. pos+m and then reads each FP16 attn_v_b row once for all
// M tokens; phase D stages GatedNorm per token and reads each attn_output row once. All global accesses use the
// address_space(1) qualifiers of vj_ling_mla_w4.hip, so the ABI's uint64_t fields compile to global loads/stores.
// ---------------------------------------------------------------------------------------------------------
VJ_DEV uint16_t mla_gld_u16(uint64_t a) { return *reinterpret_cast<GPU16>(a); }

VJ_DEV void mla_load16_w(uint64_t addr, uint32_t& x, uint32_t& y, uint32_t& z, uint32_t& w) {
    const uint32_t __attribute__((ext_vector_type(4))) v = *reinterpret_cast<GPV4>(addr);
    x = v[0]; y = v[1]; z = v[2]; w = v[3];
}

// One VJ_Q4_DOT8 row block against all TM staged activations (permuted SoA s_q): one weight load and one FP16
// scale load per 32-weight block, then the XOR-8 dot for each token. C is the widest activation (LDS stride).
template <uint32_t TM, uint32_t C>
VJ_DEV void mla_gemv_w4_row_m(uint64_t wr, uint64_t wdr, const uint32_t* __restrict__ sq, const float* __restrict__ xs,
                              const int32_t* __restrict__ sx8, uint32_t ns, uint32_t sub, Y4& y) {
    constexpr uint32_t NB = C / 32u;
    y = Y4{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (uint32_t b_ = sub; b_ < ns; b_ += 32u) {
        uint32_t b = b_;
        VJ_OPAQUE(b);
        uint32_t w0, w1, w2, w3;
        mla_load16_w(wr + (static_cast<uint64_t>(b) << 4), w0, w1, w2, w3);
        const float ws = f16_to_f32(mla_gld_u16(wdr + (static_cast<uint64_t>(b) << 1)));
        VJ_TOKENS(TM, {
            const uint32_t* q = sq + m * (C / 4u) + b;
            int32_t d = w4_word_dot_pre(w0, q[0], q[NB], 0);
            d = w4_word_dot_pre(w1, q[2u * NB], q[3u * NB], d);
            d = w4_word_dot_pre(w2, q[4u * NB], q[5u * NB], d);
            d = w4_word_dot_pre(w3, q[6u * NB], q[7u * NB], d);
            d -= sx8[m * NB + b];
            at<m>(y) = fmaf(static_cast<float>(d), ws * xs[m * NB + b], at<m>(y));
        });
    }
    VJ_TOKENS(TM, { at<m>(y) = half_sum32(at<m>(y)); });
}

VJ_DEV void mla_proj_m_body(const MlaW4MArgs& k) {
    __shared__ uint4   s_q[kVerifyMaxM * kMaxD / 16u];
    __shared__ float   s_sc[kVerifyMaxM * kMaxNbD];
    __shared__ int32_t s_sx[kVerifyMaxM * kMaxNbD];
    __shared__ float   s_red[kVerifyMaxM * 4u];
    const MlaW4Args& a = k.p;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t ml = token_lane(tid), t = tid & 255u, lane = tid & 63u, sub = tid & 31u;
    const uint32_t d = a.d, nb = d >> 5;

    if (ml < k.M) {
        const uint64_t dl = a.delta ? a.delta + 4ull * static_cast<uint64_t>(ml) * d : 0ull;
        const uint64_t h = a.hidden + 4ull * static_cast<uint64_t>(ml) * d;
        float ss = 0.0f;
        for (uint32_t i = t; i < d; i += kThreads) {
            const float v = dl ? (mla_gld_f32(dl + 4ull * i) + mla_gld_f32(h + 4ull * i)) : mla_gld_f32(h + 4ull * i);
            ss = fmaf(v, v, ss);
        }
        ss = wave_sum64(ss);
        if (lane == 0u) s_red[ml * 4u + (t >> 6)] = ss;
    }
    __syncthreads();
    if (ml < k.M) {
        const uint64_t dl = a.delta ? a.delta + 4ull * static_cast<uint64_t>(ml) * d : 0ull;
        const uint64_t h = a.hidden + 4ull * static_cast<uint64_t>(ml) * d;
        const float* r = s_red + ml * 4u;
        const float inv = rsqrtf((r[0] + r[1] + r[2] + r[3]) / static_cast<float>(d) + a.eps);
        const float scale_mul = a.gate ? 1.0f : inv;
        for (uint32_t b = t >> 5; b < nb; b += 8u) {
            const uint32_t c = (b << 5) + sub;
            const float v = dl ? (mla_gld_f32(dl + 4ull * c) + mla_gld_f32(h + 4ull * c)) : mla_gld_f32(h + 4ull * c);
            const float vg = a.gate ? v * inv * mla_gld_f32(a.gate + 4ull * c) : v;
            dense_quant<true, kMaxD>(vg, c, d, scale_mul, sub, b, ml, s_q, s_sc, s_sx);
        }
    }
    if (a.delta && a.hout && wg == 0u && ml < k.M) {
        const uint64_t dl = a.delta + 4ull * static_cast<uint64_t>(ml) * d;
        const uint64_t h = a.hidden + 4ull * static_cast<uint64_t>(ml) * d;
        const uint64_t ho = a.hout + 4ull * static_cast<uint64_t>(ml) * d;
        for (uint32_t i = t; i < d; i += kThreads)
            mla_gst_f32(ho + 4ull * i, mla_gld_f32(dl + 4ull * i) + mla_gld_f32(h + 4ull * i));
    }
    __syncthreads();

    uint32_t first = 0;
#pragma unroll 1
    for (uint32_t c = 0; c < 5u; ++c) {
        const uint32_t rows = a.proj[c].rows, cols = a.proj[c].cols, ns = cols >> 5;
        if (!rows || cols != d) continue;
        const uint32_t blocks = (rows + kVerifyRowsPerWg - 1u) / kVerifyRowsPerWg;
        const uint32_t skip = first > wg ? (first - wg + nwg - 1u) / nwg * nwg : 0u;
        for (uint32_t g = wg + skip; g < first + blocks; g += nwg) {
            const uint32_t r = (g - first) * kVerifyRowsPerWg + (tid >> 5);
            if (r < rows) {
                Y4 y;
                VJ_WITH_M(k.M, {
                    mla_gemv_w4_row_m<TM, kMaxD>(
                        a.proj[c].w + static_cast<uint64_t>(r) * (cols >> 1),
                        a.proj[c].ws + static_cast<uint64_t>(r) * ns * 2u,
                        reinterpret_cast<const uint32_t*>(s_q), s_sc, s_sx, ns, sub, y);
                    if (sub == 0u)
                        VJ_TOKENS(TM, { mla_gst_f32(a.proj[c].y + 4ull * (static_cast<uint64_t>(m) * rows + r), at<m>(y)); });
                });
            }
        }
        first += blocks;
    }
}

VJ_DEV void mla_post_m_body(const MlaW4MArgs& k) {
    __shared__ float s_kvn[kVerifyMaxM * kMaxKvW4];
    __shared__ float s_kpe[kVerifyMaxM * kMaxRopeW4];
    const MlaW4Args& a = k.p;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t ml = token_lane(tid), t = tid & 255u;
    const uint32_t lane = tid & 63u, sub = tid & 31u;
    const uint32_t wave_t = t >> 6, hw_t = t >> 5;
    const uint32_t kv_lora = a.kv_lora, rope = a.rope, nope = a.nope, heads = a.heads;

    if (wg == 0u) {
        const uint32_t nb = kv_lora >> 5;
        if (ml < k.M) {
            const float theta = static_cast<float>(a.pos + ml);
            const uint64_t kvl = a.kvl + 4ull * static_cast<uint64_t>(ml) * kv_lora;
            const uint64_t kvn = a.kvn + 4ull * static_cast<uint64_t>(ml) * kv_lora;
            const uint64_t kpe = a.kpe + 4ull * static_cast<uint64_t>(ml) * rope;
            float ss = 0.0f;
            for (uint32_t c = lane; c < kv_lora; c += 64u) {
                const float x = mla_gld_f32(kvl + 4ull * c);
                ss = fmaf(x, x, ss);
            }
            ss = wave_sum64(ss);
            const float inv = rsqrtf(ss / static_cast<float>(kv_lora) + a.eps);
            for (uint32_t b = hw_t; b < nb; b += 8u) {
                const uint32_t c = (b << 5) + sub;
                if (c < kv_lora) {
                    const float v = (mla_gld_f32(kvl + 4ull * c) * inv) * mla_gld_f32(a.kv_norm_gamma + 4ull * c);
                    s_kvn[ml * kMaxKvW4 + c] = v;
                    mla_gst_f32(kvn + 4ull * c, v);
                }
            }
            if (wave_t == 0u) {
                const uint32_t half = rope >> 1;
                for (uint32_t p = lane; p < half; p += 64u) {
                    const float x = mla_gld_f32(kpe + 4ull * p);
                    const float yv = mla_gld_f32(kpe + 4ull * (p + half));
                    float s, c;
                    sincosf(theta * mla_gld_f32(a.rope_invf + 4ull * p), &s, &c);
                    const float o0 = x * c - yv * s, o1 = x * s + yv * c;
                    s_kpe[ml * kMaxRopeW4 + p] = o0;
                    s_kpe[ml * kMaxRopeW4 + p + half] = o1;
                    mla_gst_f32(kpe + 4ull * p, o0);
                    mla_gst_f32(kpe + 4ull * (p + half), o1);
                }
            }
        }
        __syncthreads();
        if (ml < k.M) {
            const uint32_t pt = a.page_tokens;
            const uint32_t pos = a.pos + ml;
            if (!pt) {
                if (t == 0u) mla_set_status(a.status, 1u, 0u);
            } else {
                const uint32_t page = pos / pt;
                const uint32_t phys = a.page_table ? mla_gld_u32(a.page_table + 4ull * page) : 0u;
                const uint32_t pages = 1u;
                if (page >= pages) {
                    if (t == 0u) mla_set_status(a.status, 1u, 0u);
                } else {
                    const uint64_t row = static_cast<uint64_t>(phys) * pt + (pos % pt);
                    for (uint32_t i = t; i < kv_lora; i += kThreads)
                        mla_gst_u16(a.cache_k + 2ull * (row * kv_lora + i), mla_f32_to_f16_bits(s_kvn[ml * kMaxKvW4 + i]));
                    for (uint32_t i = t; i < rope; i += kThreads)
                        mla_gst_u16(a.cache_v + 2ull * (row * rope + i), mla_f32_to_f16_bits(s_kpe[ml * kMaxRopeW4 + i]));
                }
            }
        }
    }

    // q_rope split-half rotation, in place, per (token, head).
    {
        const uint32_t half = rope >> 1;
        if (ml < k.M) {
            const float theta = static_cast<float>(a.pos + ml);
            const uint64_t qp = a.qp + 4ull * static_cast<uint64_t>(ml) * heads * rope;
            for (uint32_t h = wg * 4u + wave_t; h < heads; h += nwg * 4u) {
                const uint64_t base = qp + 4ull * static_cast<uint64_t>(h) * rope;
                for (uint32_t p = lane; p < half; p += 64u) {
                    const float x = mla_gld_f32(base + 4ull * p);
                    const float yv = mla_gld_f32(base + 4ull * (p + half));
                    float s, c;
                    sincosf(theta * mla_gld_f32(a.rope_invf + 4ull * p), &s, &c);
                    mla_gst_f32(base + 4ull * p, x * c - yv * s);
                    mla_gst_f32(base + 4ull * (p + half), x * s + yv * c);
                }
            }
        }
    }

    // MlaAbsorb: one FP16 attn_k_b row per 32-lane half-wave, all M tokens sharing each weight load.
    {
        const uint64_t total = static_cast<uint64_t>(heads) * kv_lora;
        for (uint64_t e = static_cast<uint64_t>(wg) * 32u + (tid >> 5); e < total;
             e += static_cast<uint64_t>(nwg) * 32u) {
            const uint32_t h = static_cast<uint32_t>(e / kv_lora);
            const uint64_t qb = static_cast<uint64_t>(h) * nope;
            const uint64_t wrow = a.kb + 2ull * e * nope;
            Y4 y;
            VJ_WITH_M(k.M, {
                y = Y4{0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t n = sub; n < nope; n += 32u) {
                    const float wv = f16_to_f32(mla_gld_u16(wrow + 2ull * n));
                    VJ_TOKENS(TM, {
                        const uint64_t qbase = a.qn + 4ull * (static_cast<uint64_t>(m) * heads * nope + qb + n);
                        at<m>(y) = fmaf(wv, mla_gld_f32(qbase), at<m>(y));
                    });
                }
                VJ_TOKENS(TM, {
                    const float s = half_sum32(at<m>(y));
                    if (sub == 0u) {
                        const uint64_t abase = a.qa + 4ull * (static_cast<uint64_t>(m) * heads * kv_lora + e);
                        mla_gst_f32(abase, s);
                    }
                });
            });
        }
    }
}

// One Split-KV barrier gate over a 128 B per-head line: counter at byte `coff` (0 or 4), sense at `soff` (64 or 68).
// Called by all threads of the work-group after the pre-gate __syncthreads(); includes the post-gate fence and the
// L1 invalidation of the M = 1 protocol (vj_ling_mla_latent_w4).
VJ_DEV void mla_split_gate(uint64_t hbar, uint32_t wph0, uint32_t tid, uint32_t coff, uint32_t soff,
                           uint64_t status) {
    if (tid == 0u) {
        __threadfence();
        const uint32_t old_sense = mla_ld_glc_slc(hbar + soff);
        using LGPU32 = uint32_t __attribute__((address_space(1)))*;
        LGPU32 hb = reinterpret_cast<LGPU32>(hbar);
        const uint32_t arrived = __atomic_fetch_add(&hb[coff >> 2], 1u, __ATOMIC_RELAXED) + 1u;
        if (arrived == wph0) {
            mla_st_glc_slc(hbar + coff, 0u);
            asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
            __threadfence();
            mla_st_glc_slc(hbar + soff, old_sense ^ 1u);
        } else {
            const uint64_t t0s = static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
            for (uint32_t spin = 0u;; ++spin) {
                if (mla_ld_glc_slc(hbar + soff) != old_sense) break;
                if ((static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime()) - t0s) >= 200000000ull ||
                    vegajet::vmar::ar_spin_abort(nullptr, spin)) {
                    mla_set_status(status, 1u, 0u);
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    asm volatile("buffer_wbinvl1" ::: "memory");
    __syncthreads();
}

VJ_DEV void mla_latent_m_body(const MlaW4MArgs& k) {
    __shared__ float s_at[kVerifyMaxM * 512u + 512u];
    const MlaW4Args& a = k.p;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t lane = tid & 63u, wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t heads_g = a.lat_heads;
    const uint32_t wph0 = (heads_g > 0u && nwg >= heads_g) ? (nwg / heads_g) : 1u;
    if (wg >= (wph0 > 1u ? heads_g * wph0 : heads_g)) return;
    const uint32_t h = wph0 > 1u ? (wg / wph0) : wg;
    const uint32_t rank = a.lat_rank, rot = a.lat_rot_dim;
    const float scale = a.lat_scale;
    const uint32_t sp = wg % wph0;
    const bool split_kv = (a.lat_ws != 0ull) && (wph0 > 1u);
    const uint32_t row_b = rank << 1, rot_b = rot << 1;
    const uint32_t vds = 128u;
    const uint32_t vo = (lane >> 1) << 2;
    const uint32_t sh = (lane & 1u) << 4;
    const uint32_t vor = lane < rot ? vo : 0u;
    const uint32_t o0 = vo + vds * ((wave * 64u < rank) ? wave : 0u);
    const uint32_t o1 = vo + vds * ((wave * 64u + 256u < rank) ? (wave + 4u) : 0u);
    const uint64_t hbar = a.lat_ws + kMlaW4SplitDataBytes + static_cast<uint64_t>(h) * 128ull;
    float* s_lv = s_at + kVerifyMaxM * 512u;

    for (uint32_t ml = 0; ml < k.M; ++ml) {
        const uint32_t tokens = a.pos + ml + 1u;
        const uint64_t qh = a.lat_query +
                            4ull * (static_cast<uint64_t>(ml) * a.lat_heads * rank + static_cast<uint64_t>(h) * rank);
        const uint64_t rqh = a.lat_rot_query +
                             4ull * (static_cast<uint64_t>(ml) * a.lat_heads * rot + static_cast<uint64_t>(h) * rot);
        float* s_lat = s_at + ml * 512u;
        const uint32_t tok_lo = split_kv ? static_cast<uint32_t>((static_cast<uint64_t>(tokens) * sp) / wph0) : 0u;
        const uint32_t tok_hi =
            split_kv ? static_cast<uint32_t>((static_cast<uint64_t>(tokens) * (sp + 1u)) / wph0) : tokens;
        for (uint32_t kk = tid; kk < 512u; kk += kThreads) s_lat[kk] = (kk < rank) ? mla_gld_f32(qh + 4ull * kk) : 0.0f;
        const float qr = (rot != 0u && lane < rot) ? mla_gld_f32(rqh + 4ull * lane) : 0.0f;
        __syncthreads();
        float mx = -INFINITY, den = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
        for (uint32_t c0 = tok_lo; c0 < tok_hi; c0 += 512u) {
            const uint32_t c1 = min(tok_hi, c0 + 512u);
#pragma unroll 1
            for (uint32_t t = c0 + wave; t < c1; t += 4u) {
                const uint64_t lrow = a.lat_latent + static_cast<uint64_t>(t) * row_b;
                const uint64_t rrow = rot ? (a.lat_rot_key + static_cast<uint64_t>(t) * rot_b) : lrow;
                float sc = 0.0f;
#pragma unroll 1
                for (uint32_t w = 0; w < 4u; ++w) {
                    const uint32_t cw0 = (w * 64u < rank) ? w : 0u;
                    const uint32_t cw1 = (w * 64u + 256u < rank) ? (w + 4u) : 0u;
                    sc = fmaf(s_lat[w * 64u + lane], mla_lat_word16(lrow, vo + vds * cw0, sh), sc);
                    sc = fmaf(s_lat[w * 64u + 256u + lane], mla_lat_word16(lrow, vo + vds * cw1, sh), sc);
                }
                sc = fmaf(qr, mla_lat_word16(rrow, vor, sh), sc);
                const float total = wave_sum64(sc);
                if (lane == 0u) s_lv[t - c0] = total;
            }
            __syncthreads();
#pragma unroll 1
            for (uint32_t t = c0; t < c1; ++t) {
                const uint64_t lrow = a.lat_latent + static_cast<uint64_t>(t) * row_b;
                const float l0 = mla_lat_word16(lrow, o0, sh);
                const float l1 = mla_lat_word16(lrow, o1, sh);
                const float sum = s_lv[t - c0];
                if (sum != -INFINITY) {
                    const float score = sum * scale;
                    const float next = fmaxf(mx, score);
                    const float keep = isinf(mx) ? 0.0f : __expf(mx - next);
                    const float w = __expf(score - next);
                    den = den * keep + w;
                    mx = next;
                    acc0 = fmaf(w, l0, acc0 * keep);
                    acc1 = fmaf(w, l1, acc1 * keep);
                }
            }
            __syncthreads();
        }
        float out0, out1;
        if (split_kv) {
            const uint64_t slot = a.lat_ws + static_cast<uint64_t>(wg) * kMlaW4SplitSlotBytes;
            mla_st_f32_glc_slc(slot + static_cast<uint64_t>(tid) * 4ull, acc0);
            mla_st_f32_glc_slc(slot + static_cast<uint64_t>(tid + 256u) * 4ull, acc1);
            if (tid == 0u) {
                mla_st_f32_glc_slc(slot + 512ull * 4ull, mx);
                mla_st_f32_glc_slc(slot + 513ull * 4ull, den);
            }
            asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
            __syncthreads();
            mla_split_gate(hbar, wph0, tid, 0u, 64u, a.status);
            const uint64_t hb_f = a.lat_ws + static_cast<uint64_t>(h) * static_cast<uint64_t>(wph0) * kMlaW4SplitSlotBytes;
            float Mv = -INFINITY;
            for (uint32_t s = 0u; s < wph0; ++s)
                Mv = fmaxf(Mv, mla_gld_f32(hb_f + static_cast<uint64_t>(s) * kMlaW4SplitSlotBytes + 512ull * 4ull));
            float den_tot = 0.0f;
            out0 = 0.0f;
            out1 = 0.0f;
            for (uint32_t s = 0u; s < wph0; ++s) {
                const uint64_t off = static_cast<uint64_t>(s) * kMlaW4SplitSlotBytes;
                const float ms = mla_gld_f32(hb_f + off + 512ull * 4ull);
                if (ms == -INFINITY) continue;
                const float w = __expf(ms - Mv);
                den_tot = fmaf(mla_gld_f32(hb_f + off + 513ull * 4ull), w, den_tot);
                out0 = fmaf(mla_gld_f32(hb_f + off + static_cast<uint64_t>(tid) * 4ull), w, out0);
                out1 = fmaf(mla_gld_f32(hb_f + off + static_cast<uint64_t>(tid + 256u) * 4ull), w, out1);
            }
            const float inv = den_tot > 0.0f ? (1.0f / den_tot) : 0.0f;
            out0 *= inv;
            out1 *= inv;
        } else {
            const float inv_den = den > 0.0f ? (1.0f / den) : 0.0f;
            out0 = acc0 * inv_den;
            out1 = acc1 * inv_den;
        }
        if (tid < rank) s_lat[tid] = out0;
        if (tid + 256u < rank) s_lat[tid + 256u] = out1;
        __syncthreads();
        // All Split-KV readers of this token's slots are done before the next token overwrites them.
        if (split_kv && (ml + 1u < k.M)) mla_split_gate(hbar, wph0, tid, 4u, 68u, a.status);
    }

    // FP16 value up-projection: one attn_v_b row read per output row for all M tokens.
    const uint32_t out_dim = a.lat_out_dim;
    const uint32_t sub_wg = wph0 > 1u ? (wg % wph0) : 0u;
    const uint32_t d_stride = wph0 * 4u;
    const uint64_t row_bytes = static_cast<uint64_t>(rank) * 2u;
    for (uint32_t d = sub_wg * 4u + wave; d < out_dim; d += d_stride) {
        const uint64_t j = static_cast<uint64_t>(h) * out_dim + d;
        const uint64_t pj = a.lat_vb + j * row_bytes;
        VJ_WITH_M(k.M, {
            Y4 y{0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t kk = lane; kk < rank; kk += 64u) {
                const float wv = f16_to_f32(mla_gld_u16(pj + 2ull * kk));
                VJ_TOKENS(TM, { at<m>(y) = fmaf(wv, s_at[m * 512u + kk], at<m>(y)); });
            }
            VJ_TOKENS(TM, {
                const float acc = wave_sum64(at<m>(y));
                if (lane == 0u)
                    mla_gst_f32(a.lat_out + 4ull * (static_cast<uint64_t>(m) * a.lat_heads * out_dim + j), acc);
            });
        });
    }
}

VJ_DEV void mla_out_m_body(const MlaW4MArgs& k) {
    __shared__ uint4   s_q[kVerifyMaxM * kMaxAttrW4 / 16u];
    __shared__ float   s_sc[kVerifyMaxM * (kMaxAttrW4 / 32u)];
    __shared__ int32_t s_sx[kVerifyMaxM * (kMaxAttrW4 / 32u)];
    const MlaW4Args& a = k.p;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t ml = token_lane(tid), t = tid & 255u, sub = tid & 31u, hw = t >> 5;
    const uint32_t total = a.attn_out_cols, nb = total >> 5, vdim = a.v_head_dim;
    const uint32_t heads = total / vdim;
    if (ml < k.M) {
        for (uint32_t b = hw; b < nb; b += 8u) {
            const uint32_t c = (b << 5) + sub;
            float v = 0.0f;
            if (c < total) {
                const float g = mla_gld_f32(a.gt_va + 4ull * (static_cast<uint64_t>(ml) * heads + c / vdim));
                v = mla_gld_f32(a.o_va + 4ull * (static_cast<uint64_t>(ml) * total + c)) *
                    (1.0f / (1.0f + expf(-g)));
            }
            dense_quant<true, kMaxAttrW4>(v, c, total, 1.0f, sub, b, ml, s_q, s_sc, s_sx);
        }
    }
    __syncthreads();
    const uint32_t rows = a.attn_out_rows, cols = total, ns = cols >> 5;
    for (uint32_t r0 = wg * kVerifyRowsPerWg; r0 < rows; r0 += nwg * kVerifyRowsPerWg) {
        const uint32_t r = r0 + (tid >> 5);
        if (r < rows) {
            Y4 y;
            VJ_WITH_M(k.M, {
                mla_gemv_w4_row_m<TM, kMaxAttrW4>(
                    a.attn_out_w + static_cast<uint64_t>(r) * (cols >> 1),
                    a.attn_out_ws + static_cast<uint64_t>(r) * ns * 2u,
                    reinterpret_cast<const uint32_t*>(s_q), s_sc, s_sx, ns, sub, y);
                if (sub == 0u)
                    VJ_TOKENS(TM, { mla_gst_f32(a.attn_out_y + 4ull * (static_cast<uint64_t>(m) * rows + r), at<m>(y)); });
            });
        }
    }
}

#define VJ_MLA_W4_M(name)                                                                         \
    extern "C" __global__ void __launch_bounds__(kVerifyThreads, 1) VJ_VERIFY_VGPR               \
    vj_ling_mla_##name##_w4_m(const MlaW4MArgs k) { mla_##name##_m_body(k); }
VJ_MLA_W4_M(proj)
VJ_MLA_W4_M(post)
#undef VJ_MLA_W4_M

extern "C" __global__ void __launch_bounds__(kThreads, 6)
vj_ling_mla_latent_w4_m(const MlaW4MArgs k) { mla_latent_m_body(k); }

extern "C" __global__ void __launch_bounds__(kVerifyThreads, 1) VJ_VERIFY_VGPR
vj_ling_mla_out_w4_m(const MlaW4MArgs k) { mla_out_m_body(k); }

}  // namespace straight

// ---------------------------------------------------------------------------------------------------------
// 5. Routed experts over the union of the M tokens' experts.
// ---------------------------------------------------------------------------------------------------------
// The tokens one work-group serves: slot[m] = the routed slot (over all tokens) of token m that names expert `e`, or
// kNoSlot. Everything here is uniform in the work-group.
constexpr uint32_t kNoSlot = 0xffffffffu;
struct Union4 { int32_t e; uint32_t s0, s1, s2, s3; };

// False when an earlier token routed to the same expert (its work-group computes this pair). Experts are distinct
// within one token.
__device__ __forceinline__ bool expert_union(const int32_t* ids, uint32_t n, uint32_t M, uint32_t pair, Union4* u) {
    const int32_t e = ids[pair];
    uint32_t s[4] = {kNoSlot, kNoSlot, kNoSlot, kNoSlot};
    bool owner = true;
#pragma unroll
    for (uint32_t m = 0; m < 4u; ++m) {
        if (m < M) {
            uint32_t hit = kNoSlot;
#pragma unroll 1
            for (uint32_t j = m * n; j < (m + 1u) * n; ++j) hit = (ids[j] == e) ? j : hit;
            s[m] = hit;
            owner = owner && !(hit < pair);                // kNoSlot is larger than every pair
        }
    }
    u->e = e;
    u->s0 = s[0]; u->s1 = s[1]; u->s2 = s[2]; u->s3 = s[3];
    return owner;
}

// The slot is made opaque so its test stays a scalar compare at each use (hoisted, the four flags occupy VGPRs).
#define VJ_ONE_TOKEN(M_, slot_, acc_, ...)                                                \
    {                                                                                     \
        uint32_t slot = slot_;                                                            \
        VJ_OPAQUE_S(slot);                                                                \
        if (slot != kNoSlot) { constexpr uint32_t m = M_; float& acc = acc_; __VA_ARGS__ } \
    }
#define VJ_EACH_TOKEN(u, ...)                                                             \
    {                                                                                     \
        VJ_ONE_TOKEN(0u, (u).s0, a0, __VA_ARGS__)                                         \
        VJ_ONE_TOKEN(1u, (u).s1, a1, __VA_ARGS__)                                         \
        VJ_ONE_TOKEN(2u, (u).s2, a2, __VA_ARGS__)                                         \
        VJ_ONE_TOKEN(3u, (u).s3, a3, __VA_ARGS__)                                         \
    }

// Constant block sizes that are not powers of two, as shift/add with an opaque tie: LLVM then keeps
// v_mul_lo_u32 out of the inner dequant loops (same trick as blk_off<> in vj_ling_kq_moe.hip).
__device__ __forceinline__ uint32_t blk_off_34(uint32_t s) {
    uint32_t t = s << 5;
    VJ_OPAQUE(t);
    return t + (s << 1);
}
__device__ __forceinline__ uint32_t blk_off_18(uint32_t s) {
    uint32_t t = s << 4;
    VJ_OPAQUE(t);
    return t + (s << 1);
}

__device__ __forceinline__ int32_t sum16_m(const uint4& x) {
    int32_t s = 0;
    s = sdot4(0x01010101u, x.x, s);
    s = sdot4(0x01010101u, x.y, s);
    s = sdot4(0x01010101u, x.z, s);
    s = sdot4(0x01010101u, x.w, s);
    return s;
}

// Data-dependency tie: x becomes available only after dep (emits no instruction; keeps the next pass from
// being hoisted above the previous pass's loop by LICM/MachineScheduler).
__device__ __forceinline__ void tie_u32(uint32_t& x, float dep) {
    VJ_AFTER(x, __float_as_uint(dep));
}
__device__ __forceinline__ void tie_i32(uint32_t& x, int32_t dep) {
    VJ_AFTER(x, static_cast<uint32_t>(dep));
}

// 32 int8 activations through a cached MUBUF load with a scalar row offset (soffset).
__device__ __forceinline__ X8 ld_x8_buf_s(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff) {
    const uint4 lo = buf_b128(r, voff, soff);
    const uint4 hi = buf_b128(r, voff + 16u, soff);
    X8 x;
    x.a0 = lo.x; x.a1 = lo.y; x.a2 = lo.z; x.a3 = lo.w;
    x.a4 = hi.x; x.a5 = hi.y; x.a6 = hi.z; x.a7 = hi.w;
    return x;
}

// ---- Gate / up over up to 4 activation rows -------------------------------------------------------------
// Q4_K / Q5_K pair: one cached MUBUF read of the 16 B header and 32 B qs, held in registers across both
// sub-block passes; each sub-block is accumulated over every served token in pair_accum_buf<>'s order.
template <uint32_t TY>
__device__ __forceinline__ void gu_pair_kq_m(__amdgpu_buffer_rsrc_t rw, uint32_t row_voff, uint32_t s0,
                                             __amdgpu_buffer_rsrc_t rx, __amdgpu_buffer_rsrc_t rd,
                                             uint32_t kk, uint32_t ks, const Union4& u,
                                             float& a0, float& a1, float& a2, float& a3) {
    constexpr uint32_t QOFF = (TY == 12u) ? 16u : 48u;
    const uint32_t blk = s0 >> 3;
    const uint32_t boff = (TY == 12u) ? blk_off<144u>(blk) : blk_off<176u>(blk);
    const uint32_t bv = row_voff + boff;
    const uint32_t j0 = s0 & 7u;
    const K4Hdr2 hd = q4k_hdr2(rw, bv, j0 >> 1);
    const float d = fp16_u16(hd.h0), dmin = fp16_u16(hd.h0 >> 16);
    const uint32_t sm = hd.sm;
    const uint32_t qv = bv + QOFF + 32u * (j0 >> 1);
    const uint4 qlo = buf_b128(rw, qv);
    const uint4 qhi = buf_b128(rw, qv + 16u);
    uint4 hlo = make_uint4(0u, 0u, 0u, 0u), hhi = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (TY == 13u) {
        hlo = buf_b128(rw, bv + 16u);
        hhi = buf_b128(rw, bv + 32u);
    }
    VJ_EACH_TOKEN(u, {
        uint32_t lo4 = 0x0F0F0F0Fu;
        VJ_OPAQUE_S(lo4);
        const uint32_t xdv = buf_b32(rd, 4u * s0, 4u * (m * ks));
        const float x0 = __uint_as_float(xdv);
        const X8 xe = ld_x8_buf_s(rx, 32u * s0, m * kk);
        int32_t dlo = 0;
        if constexpr (TY == 12u) {
            dlo = sdot4(qlo.x & lo4, xe.a0, dlo); dlo = sdot4(qlo.y & lo4, xe.a1, dlo);
            dlo = sdot4(qlo.z & lo4, xe.a2, dlo); dlo = sdot4(qlo.w & lo4, xe.a3, dlo);
            dlo = sdot4(qhi.x & lo4, xe.a4, dlo); dlo = sdot4(qhi.y & lo4, xe.a5, dlo);
            dlo = sdot4(qhi.z & lo4, xe.a6, dlo); dlo = sdot4(qhi.w & lo4, xe.a7, dlo);
        } else {
            dlo = sdot4(q5_nib(qlo.x, hlo.x, 0u, j0), xe.a0, dlo);
            dlo = sdot4(q5_nib(qlo.y, hlo.y, 0u, j0), xe.a1, dlo);
            dlo = sdot4(q5_nib(qlo.z, hlo.z, 0u, j0), xe.a2, dlo);
            dlo = sdot4(q5_nib(qlo.w, hlo.w, 0u, j0), xe.a3, dlo);
            dlo = sdot4(q5_nib(qhi.x, hhi.x, 0u, j0), xe.a4, dlo);
            dlo = sdot4(q5_nib(qhi.y, hhi.y, 0u, j0), xe.a5, dlo);
            dlo = sdot4(q5_nib(qhi.z, hhi.z, 0u, j0), xe.a6, dlo);
            dlo = sdot4(q5_nib(qhi.w, hhi.w, 0u, j0), xe.a7, dlo);
        }
        const int32_t slo = sum32(xe);
        acc += x0 * (d * float(sm & 0xFFu) * float(dlo) -
                     dmin * float((sm >> 16) & 0xFFu) * float(slo));
    })
    const uint32_t s0b = s0 + 1u;
    VJ_EACH_TOKEN(u, {
        uint32_t lo4 = 0x0F0F0F0Fu;
        VJ_OPAQUE_S(lo4);
        uint32_t sh = 4u;
        VJ_OPAQUE_S(sh);
        const uint32_t xdv = buf_b32(rd, 4u * s0b, 4u * (m * ks));
        const float x1 = __uint_as_float(xdv);
        const X8 xo = ld_x8_buf_s(rx, 32u * s0b, m * kk);
        int32_t dhi = 0;
        if constexpr (TY == 12u) {
            dhi = sdot4((qlo.x >> sh) & lo4, xo.a0, dhi); dhi = sdot4((qlo.y >> sh) & lo4, xo.a1, dhi);
            dhi = sdot4((qlo.z >> sh) & lo4, xo.a2, dhi); dhi = sdot4((qlo.w >> sh) & lo4, xo.a3, dhi);
            dhi = sdot4((qhi.x >> sh) & lo4, xo.a4, dhi); dhi = sdot4((qhi.y >> sh) & lo4, xo.a5, dhi);
            dhi = sdot4((qhi.z >> sh) & lo4, xo.a6, dhi); dhi = sdot4((qhi.w >> sh) & lo4, xo.a7, dhi);
        } else {
            dhi = sdot4(q5_nib(qlo.x, hlo.x, 4u, j0 + 1u), xo.a0, dhi);
            dhi = sdot4(q5_nib(qlo.y, hlo.y, 4u, j0 + 1u), xo.a1, dhi);
            dhi = sdot4(q5_nib(qlo.z, hlo.z, 4u, j0 + 1u), xo.a2, dhi);
            dhi = sdot4(q5_nib(qlo.w, hlo.w, 4u, j0 + 1u), xo.a3, dhi);
            dhi = sdot4(q5_nib(qhi.x, hhi.x, 4u, j0 + 1u), xo.a4, dhi);
            dhi = sdot4(q5_nib(qhi.y, hhi.y, 4u, j0 + 1u), xo.a5, dhi);
            dhi = sdot4(q5_nib(qhi.z, hhi.z, 4u, j0 + 1u), xo.a6, dhi);
            dhi = sdot4(q5_nib(qhi.w, hhi.w, 4u, j0 + 1u), xo.a7, dhi);
        }
        const int32_t shi = sum32(xo);
        acc += x1 * (d * float((sm >> 8) & 0xFFu) * float(dhi) -
                     dmin * float((sm >> 24) & 0xFFu) * float(shi));
    })
}

// Q6_K pair: qh is read once (32 B shared by both sub-blocks) and held in 8 VGPRs across the two sub-block
// passes; each pass loads its ql half (2 x 16 B in flight), decodes 8 weight words once, and accumulates that
// sub-block over every served token in q6_pair_accum()'s / pair_accum()'s order.
__device__ __forceinline__ void gu_q6_pair_m(const uint8_t* rowp, uint32_t s0,
                                             __amdgpu_buffer_rsrc_t rx, __amdgpu_buffer_rsrc_t rd,
                                             uint32_t kk, uint32_t ks, const Union4& u,
                                             float& a0, float& a1, float& a2, float& a3) {
    const uint8_t* b = rowp + blk_off<210u>(s0 >> 3);
    const uint32_t sub = s0 & 7u, h = sub >> 2, kq = sub & 3u;
    const uint32_t nsh = (kq >= 2u) ? 4u : 0u;
    const uint32_t hsh = 2u * kq;
    const uint8_t* ql0 = b + 64u * h;
    const uint8_t* qh = b + 128u + 32u * h;
    const uint4 qha = ld_u4_ptr(qh), qhb = ld_u4_ptr(qh + 16u);
    const uint32_t scw = u32_2al(b + 192u + 8u * h + 2u * kq);
    const float sd = fp16_u16(ld_u16(b + 208u));
    {
        const uint4 qla = ld_u4_ptr(ql0), qlc = ld_u4_ptr(ql0 + 16u);
        u32v4 w00, w01;
        w00.x = q6_nib(qla.x, qha.x, nsh, hsh); w00.y = q6_nib(qla.y, qha.y, nsh, hsh);
        w00.z = q6_nib(qla.z, qha.z, nsh, hsh); w00.w = q6_nib(qla.w, qha.w, nsh, hsh);
        w01.x = q6_nib(qlc.x, qhb.x, nsh, hsh); w01.y = q6_nib(qlc.y, qhb.y, nsh, hsh);
        w01.z = q6_nib(qlc.z, qhb.z, nsh, hsh); w01.w = q6_nib(qlc.w, qhb.w, nsh, hsh);
        VJ_EACH_TOKEN(u, {
            const uint32_t xb = m * kk;
            uint32_t scv = scw;
            VJ_OPAQUE(scv);
            int32_t t00, t01;
            {
                const uint4 xa = buf_b128(rx, 32u * s0, xb);
                int32_t d = 0, sm = 0;
                d = sdot4(w00.x, xa.x, d); d = sdot4(w00.y, xa.y, d);
                d = sdot4(w00.z, xa.z, d); d = sdot4(w00.w, xa.w, d);
                sm = sdot4(0x01010101u, xa.x, sm); sm = sdot4(0x01010101u, xa.y, sm);
                sm = sdot4(0x01010101u, xa.z, sm); sm = sdot4(0x01010101u, xa.w, sm);
                t00 = d - 32 * sm;
            }
            uint32_t off = 32u * s0 + 16u;
            tie_i32(off, t00);
            {
                const uint4 xc = buf_b128(rx, off, xb);
                int32_t d = 0, sm = 0;
                d = sdot4(w01.x, xc.x, d); d = sdot4(w01.y, xc.y, d);
                d = sdot4(w01.z, xc.z, d); d = sdot4(w01.w, xc.w, d);
                sm = sdot4(0x01010101u, xc.x, sm); sm = sdot4(0x01010101u, xc.y, sm);
                sm = sdot4(0x01010101u, xc.z, sm); sm = sdot4(0x01010101u, xc.w, sm);
                t01 = d - 32 * sm;
            }
            const uint32_t xds = buf_b32(rd, 4u * s0, 4u * (m * ks));
            acc += sd * __uint_as_float(xds) *
                   (float(static_cast<int8_t>(scv & 0xFFu)) * float(t00) +
                    float(static_cast<int8_t>((scv >> 8) & 0xFFu)) * float(t01));
        })
    }
    uint32_t s0b = s0 + 1u;
    tie_u32(s0b, a0);
    {
        uint32_t odd = s0b & 1u;
        VJ_OPAQUE(odd);
        const uint8_t* ql1 = ql0 + (odd ? 32u : 0u);
        const uint32_t hsh1 = hsh + 2u;
        const uint4 qlb = ld_u4_ptr(ql1), qld = ld_u4_ptr(ql1 + 16u);
        u32v4 w10, w11;
        w10.x = q6_nib(qlb.x, qha.x, nsh, hsh1); w10.y = q6_nib(qlb.y, qha.y, nsh, hsh1);
        w10.z = q6_nib(qlb.z, qha.z, nsh, hsh1); w10.w = q6_nib(qlb.w, qha.w, nsh, hsh1);
        w11.x = q6_nib(qld.x, qhb.x, nsh, hsh1); w11.y = q6_nib(qld.y, qhb.y, nsh, hsh1);
        w11.z = q6_nib(qld.z, qhb.z, nsh, hsh1); w11.w = q6_nib(qld.w, qhb.w, nsh, hsh1);
        VJ_EACH_TOKEN(u, {
            const uint32_t xb = m * kk;
            uint32_t scv = scw;
            VJ_OPAQUE(scv);
            int32_t t10, t11;
            {
                const uint4 xbl = buf_b128(rx, 32u * s0b, xb);
                int32_t d = 0, sm = 0;
                d = sdot4(w10.x, xbl.x, d); d = sdot4(w10.y, xbl.y, d);
                d = sdot4(w10.z, xbl.z, d); d = sdot4(w10.w, xbl.w, d);
                sm = sdot4(0x01010101u, xbl.x, sm); sm = sdot4(0x01010101u, xbl.y, sm);
                sm = sdot4(0x01010101u, xbl.z, sm); sm = sdot4(0x01010101u, xbl.w, sm);
                t10 = d - 32 * sm;
            }
            uint32_t off = 32u * s0b + 16u;
            tie_i32(off, t10);
            {
                const uint4 xdh = buf_b128(rx, off, xb);
                int32_t d = 0, sm = 0;
                d = sdot4(w11.x, xdh.x, d); d = sdot4(w11.y, xdh.y, d);
                d = sdot4(w11.z, xdh.z, d); d = sdot4(w11.w, xdh.w, d);
                sm = sdot4(0x01010101u, xdh.x, sm); sm = sdot4(0x01010101u, xdh.y, sm);
                sm = sdot4(0x01010101u, xdh.z, sm); sm = sdot4(0x01010101u, xdh.w, sm);
                t11 = d - 32 * sm;
            }
            const uint32_t xds = buf_b32(rd, 4u * s0b, 4u * (m * ks));
            acc += sd * __uint_as_float(xds) *
                   (float(static_cast<int8_t>((scv >> 16) & 0xFFu)) * float(t10) +
                    float(static_cast<int8_t>((scv >> 24) & 0xFFu)) * float(t11));
        })
    }
}

// Q8_0 / Q4_0 pair in two passes (sub-block s0, then s0 + 1) over every served token, so each block's weights
// and activation row are loaded/decoded once per pass and kept in registers across the served tokens.
template <uint32_t TY>
__device__ __forceinline__ void gu_pair_low_m(const uint8_t* rowp, uint32_t s0,
                                              __amdgpu_buffer_rsrc_t rx, __amdgpu_buffer_rsrc_t rd,
                                              uint32_t kk, uint32_t ks, const Union4& u,
                                              float& a0, float& a1, float& a2, float& a3) {
    static_assert(TY == 8u || TY == 2u, "Q8_0 or Q4_0");
    {
        const uint8_t* b0 = rowp + ((TY == 8u) ? blk_off_34(s0) : blk_off_18(s0));
        const float ds0 = fp16_u16(ld_u16(b0));
        if constexpr (TY == 8u) {
            const u32v4 w0a = ld_x4(b0 + 2u), w1a = ld_x4(b0 + 18u);
            VJ_EACH_TOKEN(u, {
                const X8 xe = ld_x8_buf_s(rx, 32u * s0, m * kk);
                const uint32_t xdv = buf_b32(rd, 4u * s0, 4u * (m * ks));
                int32_t d0 = 0;
                d0 = sdot4(w0a.x, xe.a0, d0); d0 = sdot4(w0a.y, xe.a1, d0);
                d0 = sdot4(w0a.z, xe.a2, d0); d0 = sdot4(w0a.w, xe.a3, d0);
                d0 = sdot4(w1a.x, xe.a4, d0); d0 = sdot4(w1a.y, xe.a5, d0);
                d0 = sdot4(w1a.z, xe.a6, d0); d0 = sdot4(w1a.w, xe.a7, d0);
                acc += ds0 * __uint_as_float(xdv) * float(d0);
            })
        } else {
            const u32v4 w0a = ld_x4(b0 + 2u);
            VJ_EACH_TOKEN(u, {
                uint32_t lo4 = 0x0F0F0F0Fu;
                VJ_OPAQUE_S(lo4);
                const X8 xe = ld_x8_buf_s(rx, 32u * s0, m * kk);
                const uint32_t xdv = buf_b32(rd, 4u * s0, 4u * (m * ks));
                int32_t d0 = 0;
                d0 = sdot4(w0a.x & lo4, xe.a0, d0); d0 = sdot4(w0a.y & lo4, xe.a1, d0);
                d0 = sdot4(w0a.z & lo4, xe.a2, d0); d0 = sdot4(w0a.w & lo4, xe.a3, d0);
                d0 = sdot4((w0a.x >> 4) & lo4, xe.a4, d0); d0 = sdot4((w0a.y >> 4) & lo4, xe.a5, d0);
                d0 = sdot4((w0a.z >> 4) & lo4, xe.a6, d0); d0 = sdot4((w0a.w >> 4) & lo4, xe.a7, d0);
                const int32_t s0_ = sum32(xe);
                acc += ds0 * __uint_as_float(xdv) * float(d0 - 8 * s0_);
            })
        }
    }
    uint32_t s0b = s0 + 1u;
    tie_u32(s0b, a0);
    {
        const uint8_t* b1 = rowp + ((TY == 8u) ? blk_off_34(s0b) : blk_off_18(s0b));
        const float ds1 = fp16_u16(ld_u16(b1));
        if constexpr (TY == 8u) {
            const u32v4 w0b = ld_x4(b1 + 2u), w1b = ld_x4(b1 + 18u);
            VJ_EACH_TOKEN(u, {
                const X8 xo = ld_x8_buf_s(rx, 32u * s0b, m * kk);
                const uint32_t xdv = buf_b32(rd, 4u * s0b, 4u * (m * ks));
                int32_t d1 = 0;
                d1 = sdot4(w0b.x, xo.a0, d1); d1 = sdot4(w0b.y, xo.a1, d1);
                d1 = sdot4(w0b.z, xo.a2, d1); d1 = sdot4(w0b.w, xo.a3, d1);
                d1 = sdot4(w1b.x, xo.a4, d1); d1 = sdot4(w1b.y, xo.a5, d1);
                d1 = sdot4(w1b.z, xo.a6, d1); d1 = sdot4(w1b.w, xo.a7, d1);
                acc += ds1 * __uint_as_float(xdv) * float(d1);
            })
        } else {
            const u32v4 w0b = ld_x4(b1 + 2u);
            VJ_EACH_TOKEN(u, {
                uint32_t lo4 = 0x0F0F0F0Fu;
                VJ_OPAQUE_S(lo4);
                const X8 xo = ld_x8_buf_s(rx, 32u * s0b, m * kk);
                const uint32_t xdv = buf_b32(rd, 4u * s0b, 4u * (m * ks));
                int32_t d1 = 0;
                d1 = sdot4(w0b.x & lo4, xo.a0, d1); d1 = sdot4(w0b.y & lo4, xo.a1, d1);
                d1 = sdot4(w0b.z & lo4, xo.a2, d1); d1 = sdot4(w0b.w & lo4, xo.a3, d1);
                d1 = sdot4((w0b.x >> 4) & lo4, xo.a4, d1); d1 = sdot4((w0b.y >> 4) & lo4, xo.a5, d1);
                d1 = sdot4((w0b.z >> 4) & lo4, xo.a6, d1); d1 = sdot4((w0b.w >> 4) & lo4, xo.a7, d1);
                const int32_t s1_ = sum32(xo);
                acc += ds1 * __uint_as_float(xdv) * float(d1 - 8 * s1_);
            })
        }
    }
    (void)kk; (void)ks;
}

// One plane of one row for every served token; lane L sums sub-blocks 10L .. 10L + 9 as in gu_accum().
template <uint32_t TY>
__device__ __forceinline__ void gu_accum_m(const VjLingKqGuQ8Args& k, const uint8_t* base, uint32_t e, uint32_t row,
                                           uint32_t row_bytes, uint64_t expert_stride, uint32_t row0, uint32_t lane,
                                           __amdgpu_buffer_rsrc_t rx, __amdgpu_buffer_rsrc_t rd, const Union4& u,
                                           float& a0, float& a1, float& a2, float& a3) {
    a0 = a1 = a2 = a3 = 0.0f;
    const uint32_t kk = k.k, ks = k.k >> 5;
    if constexpr (TY == 12u || TY == 13u) {
        const uint64_t wva = reinterpret_cast<uint64_t>(base) + uint64_t(e) * expert_stride +
                             uint64_t(row0) * row_bytes;
        const __amdgpu_buffer_rsrc_t rw = make_srd(wva);
        const uint32_t rowoff = __umul24(row, row_bytes);
#pragma unroll 1
        for (uint32_t i = 0; i < 5u; ++i) {
            const uint32_t s0 = 10u * lane + 2u * i;
            gu_pair_kq_m<TY>(rw, rowoff, s0, rx, rd, kk, ks, u, a0, a1, a2, a3);
        }
    } else if constexpr (TY == 14u) {
        const uint8_t* rowp = base + uint64_t(e) * expert_stride + uint64_t(row0 + row) * row_bytes;
#pragma unroll 1
        for (uint32_t i = 0; i < 5u; ++i) {
            const uint32_t s0 = 10u * lane + 2u * i;
            gu_q6_pair_m(rowp, s0, rx, rd, kk, ks, u, a0, a1, a2, a3);
        }
    } else {
        const uint8_t* rowp = base + uint64_t(e) * expert_stride + uint64_t(row0 + row) * row_bytes;
#pragma unroll 1
        for (uint32_t i = 0; i < 5u; ++i) {
            const uint32_t s0 = 10u * lane + 2u * i;
            gu_pair_low_m<TY>(rowp, s0, rx, rd, kk, ks, u, a0, a1, a2, a3);
        }
    }
    VJ_EACH_TOKEN(u, {
        (void)m; (void)slot;
        acc += kq_xor_f32<4>(acc);
        acc += kq_xor_f32<2>(acc);
        acc += kq_xor_f32<1>(acc);
    })
}

template <uint32_t GTY, uint32_t UTY>
__device__ __forceinline__ void gu_q8_m_body(const VjLingKqGuQ8MArgs& a) {
    __shared__ float wave_amax[4u * (kRowsGuQ8 / 8u)];
    __shared__ float s_gate[4u * 256u];
    const VjLingKqGuQ8Args& k = a.b;
    if (blockIdx.y >= a.M * k.nslots || (blockIdx.x + 1u) * kRowsGuQ8 > k.rows) return;   // uniform
    Union4 u;
    if (!expert_union(k.ids, k.nslots, a.M, blockIdx.y, &u)) return;
    const __amdgpu_buffer_rsrc_t rx = make_srd(reinterpret_cast<uint64_t>(k.xq));
    const __amdgpu_buffer_rsrc_t rd = make_srd(reinterpret_cast<uint64_t>(k.xd));
    float a0, a1, a2, a3;
    {
        uint32_t tt = threadIdx.x;
        VJ_OPAQUE(tt);
        const uint32_t row = blockIdx.x * kRowsGuQ8 + (tt >> 3);
        const uint32_t lane = tt & 7u;
        gu_accum_m<GTY>(k, reinterpret_cast<const uint8_t*>(k.gate), uint32_t(u.e), row, k.gate_row_bytes,
                        k.gate_expert_stride, k.gate_row0, lane, rx, rd, u, a0, a1, a2, a3);
    }
    {
        uint32_t ts = threadIdx.x;
        VJ_OPAQUE(ts);
        VJ_EACH_TOKEN(u, { s_gate[m * 256u + ts] = acc; })
    }
    {
        uint32_t tt = threadIdx.x;
        VJ_OPAQUE(tt);
        const uint32_t row = blockIdx.x * kRowsGuQ8 + (tt >> 3);
        const uint32_t lane = tt & 7u;
        gu_accum_m<UTY>(k, reinterpret_cast<const uint8_t*>(k.up), uint32_t(u.e), row, k.up_row_bytes,
                        k.up_expert_stride, k.up_row0, lane, rx, rd, u, a0, a1, a2, a3);
    }
    // gu_q8_body()'s activation and quantizer, per token
    {
        uint32_t tt = threadIdx.x;
        VJ_OPAQUE(tt);
        VJ_EACH_TOKEN(u, {
            const float ag = s_gate[m * 256u + tt];
            float sil = ag / (1.0f + __expf(-ag));
            if (k.clamp > 0.0f) {
                sil = fminf(sil, k.clamp);
                acc = fmaxf(fminf(acc, k.clamp), -k.clamp);
            }
            acc = sil * acc;
            float mx = fabsf(acc);
            mx = fmaxf(mx, kq_xor_f32<8>(mx));
            mx = fmaxf(mx, kq_xor_f32<16>(mx));
            mx = fmaxf(mx, kq_xor_f32<32>(mx));
            if ((tt & 63u) == 0u) wave_amax[m * 4u + (tt >> 6)] = mx;
        })
    }
    __syncthreads();
    {
        uint32_t tt = threadIdx.x;
        VJ_OPAQUE(tt);
        const uint32_t g = blockIdx.x;
        const uint32_t row = g * kRowsGuQ8 + (tt >> 3);
        VJ_EACH_TOKEN(u, {
            const float* w = wave_amax + m * 4u;
            const float amax = fmaxf(0.0f, fmaxf(fmaxf(w[0], w[1]), fmaxf(w[2], w[3])));
            const float dd = amax / 127.0f;
            const float id = dd != 0.0f ? 1.0f / dd : 0.0f;
            if ((tt & 7u) == 0u) k.out_q8[uint64_t(slot) * k.q8_stride + row] = static_cast<int8_t>(roundf(acc * id));
            if (tt == 0u) k.out_d[uint64_t(slot) * k.d_stride + g] = static_cast<float>(static_cast<_Float16>(dd));
        })
    }
}

// ---- Down ------------------------------------------------------------------------------------------------
// Q4_K / Q5_K: one 256-value superblock per pass; the lane's 8 nibble words and packed header scales are
// decoded once and shared by every served token, whose mid activation is read through cached MUBUF. FP32 order
// matches down_kq_half<>() exactly (both sub-block terms summed before the single +=).
template <uint32_t TY>
__device__ __forceinline__ void down_kq_m(const VjLingKqDownArgs& k, __amdgpu_buffer_rsrc_t rw, uint32_t rowoff,
                                          __amdgpu_buffer_rsrc_t rq, __amdgpu_buffer_rsrc_t rqd,
                                          uint32_t lane, const Union4& u,
                                          float& a0, float& a1, float& a2, float& a3) {
    constexpr uint32_t QOFF = (TY == 12u) ? 16u : 48u;
    const uint32_t pair = lane >> 1, half = lane & 1u, j0 = 2u * pair;
    const uint32_t nb = k.k >> 8;
    uint32_t g = 0;
    do {
        const uint32_t bv = rowoff + ((TY == 12u) ? blk_off<144u>(g) : blk_off<176u>(g));
        const K4Hdr2 hd = q4k_hdr2(rw, bv, pair);
        const float d = fp16_u16(hd.h0), dmin = fp16_u16(hd.h0 >> 16);
        const uint32_t sm = hd.sm;
        const uint32_t qoff = QOFF + 32u * pair + 16u * half;
        uint32_t n0, n1, n2, n3, n4, n5, n6, n7;
        {
            const uint4 q = buf_b128(rw, bv + qoff);
            if constexpr (TY == 12u) {
                const uint32_t lo4 = 0x0F0F0F0Fu;
                n0 = q.x & lo4; n1 = q.y & lo4; n2 = q.z & lo4; n3 = q.w & lo4;
                n4 = (q.x >> 4) & lo4; n5 = (q.y >> 4) & lo4;
                n6 = (q.z >> 4) & lo4; n7 = (q.w >> 4) & lo4;
            } else {
                const uint4 hq = buf_b128(rw, bv + 16u + 16u * half);
                n0 = q5_nib(q.x, hq.x, 0u, j0); n1 = q5_nib(q.y, hq.y, 0u, j0);
                n2 = q5_nib(q.z, hq.z, 0u, j0); n3 = q5_nib(q.w, hq.w, 0u, j0);
                n4 = q5_nib(q.x, hq.x, 4u, j0 + 1u); n5 = q5_nib(q.y, hq.y, 4u, j0 + 1u);
                n6 = q5_nib(q.z, hq.z, 4u, j0 + 1u); n7 = q5_nib(q.w, hq.w, 4u, j0 + 1u);
            }
        }
        const uint32_t xoff = (g << 8) + (((lane >> 1) << 6) | ((lane & 1u) << 4));
        const uint32_t doff = 4u * ((g << 3) + (lane & 6u));
        VJ_EACH_TOKEN(u, {
            const uint32_t xbase = slot * k.mid_stride;
            const uint32_t dbase = 4u * (slot * k.mid_d_stride);
            const uint2 xdv = buf_b64(rqd, doff, dbase);
            const float x0 = __uint_as_float(xdv.x), x1 = __uint_as_float(xdv.y);
            const uint4 xl = buf_b128(rq, xoff, xbase);
            int32_t dl = 0;
            dl = sdot4(n0, xl.x, dl); dl = sdot4(n1, xl.y, dl);
            dl = sdot4(n2, xl.z, dl); dl = sdot4(n3, xl.w, dl);
            const int32_t sl = sum16_m(xl);
            const float t0 = x0 * (d * float(sm & 0xFFu) * float(dl) -
                                   dmin * float((sm >> 16) & 0xFFu) * float(sl));
            asm volatile("" ::: "memory");
            const uint4 xh = buf_b128(rq, xoff + 32u, xbase);
            int32_t dh = 0;
            dh = sdot4(n4, xh.x, dh); dh = sdot4(n5, xh.y, dh);
            dh = sdot4(n6, xh.z, dh); dh = sdot4(n7, xh.w, dh);
            const int32_t sh = sum16_m(xh);
            const float t1 = x1 * (d * float((sm >> 8) & 0xFFu) * float(dh) -
                                   dmin * float((sm >> 24) & 0xFFu) * float(sh));
            acc += t0 + t1;
        })
        ++g;
    } while (g < nb);
}

// Q6_K / Q8_0 / Q4_0 down: weights decoded once per 32-element group, activation row per slot through cached
// MUBUF; FP32 order matches down_row_other<>().
template <uint32_t TY>
__device__ __forceinline__ void down_other_m(const VjLingKqDownArgs& k, const uint8_t* rowp,
                                             __amdgpu_buffer_rsrc_t rq, __amdgpu_buffer_rsrc_t rqd,
                                             uint32_t lane, const Union4& u,
                                             float& a0, float& a1, float& a2, float& a3) {
    const uint32_t ng = k.k >> 5;
#pragma unroll 1
    for (uint32_t s = lane; s < ng; s += 8u) {
        if constexpr (TY == 14u) {
            const uint32_t sub = s & 7u, h = sub >> 2, kq = sub & 3u;
            const uint8_t* b = rowp + blk_off<210u>(s >> 3);
            const uint32_t nsh = (kq >= 2u) ? 4u : 0u;
            const uint32_t hsh = 2u * kq;
            const uint32_t sc_off = 192u + 8u * h + 2u * kq;
            const uint8_t* ql = b + 64u * h + (kq & 1u) * 32u;
            const uint8_t* qhp = b + 128u + 32u * h;
            const u32v4 l0 = ld_x4(ql), h0 = ld_x4(qhp);
            const uint32_t v0 = q6_nib(l0.x, h0.x, nsh, hsh), v1 = q6_nib(l0.y, h0.y, nsh, hsh);
            const uint32_t v2 = q6_nib(l0.z, h0.z, nsh, hsh), v3 = q6_nib(l0.w, h0.w, nsh, hsh);
            asm volatile("" ::: "memory");
            const u32v4 l1 = ld_x4(ql + 16u), h1 = ld_x4(qhp + 16u);
            const uint32_t v4 = q6_nib(l1.x, h1.x, nsh, hsh), v5 = q6_nib(l1.y, h1.y, nsh, hsh);
            const uint32_t v6 = q6_nib(l1.z, h1.z, nsh, hsh), v7 = q6_nib(l1.w, h1.w, nsh, hsh);
            const uint32_t scw = ld_u16(b + sc_off);
            const float dd = fp16_u16(ld_u16(b + 208u));
            const float sc0 = float(static_cast<int8_t>(scw & 0xFFu));
            const float sc1 = float(static_cast<int8_t>((scw >> 8) & 0xFFu));
            VJ_EACH_TOKEN(u, {
                const X8 x = ld_x8_buf_s(rq, 32u * s, slot * k.mid_stride);
                int32_t d0 = 0, d1 = 0;
                d0 = sdot4(v0, x.a0, d0); d0 = sdot4(v1, x.a1, d0);
                d0 = sdot4(v2, x.a2, d0); d0 = sdot4(v3, x.a3, d0);
                d1 = sdot4(v4, x.a4, d1); d1 = sdot4(v5, x.a5, d1);
                d1 = sdot4(v6, x.a6, d1); d1 = sdot4(v7, x.a7, d1);
                const uint2 sm = sum_half16(x);
                const uint32_t xs = buf_b32(rqd, 4u * s, 4u * (slot * k.mid_d_stride));
                const float xds = __uint_as_float(xs);
                acc += dd * xds * (sc0 * float(d0 - 32 * static_cast<int32_t>(sm.x)) +
                                   sc1 * float(d1 - 32 * static_cast<int32_t>(sm.y)));
            })
        } else if constexpr (TY == 8u) {
            const uint8_t* b = rowp + blk_off_34(s);
            const u32v4 q0 = ld_x4(b + 2u), q1 = ld_x4(b + 18u);
            const float ds = fp16_u16(ld_u16(b));
            VJ_EACH_TOKEN(u, {
                const X8 x = ld_x8_buf_s(rq, 32u * s, slot * k.mid_stride);
                int32_t d = 0;
                d = sdot4(q0.x, x.a0, d); d = sdot4(q0.y, x.a1, d);
                d = sdot4(q0.z, x.a2, d); d = sdot4(q0.w, x.a3, d);
                d = sdot4(q1.x, x.a4, d); d = sdot4(q1.y, x.a5, d);
                d = sdot4(q1.z, x.a6, d); d = sdot4(q1.w, x.a7, d);
                const uint32_t xs = buf_b32(rqd, 4u * s, 4u * (slot * k.mid_d_stride));
                acc += ds * __uint_as_float(xs) * float(d);
            })
        } else {
            static_assert(TY == 2u, "Q6_K, Q8_0 or Q4_0");
            const uint8_t* b = rowp + blk_off_18(s);
            const u32v4 w = ld_x4(b + 2u);
            const float ds = fp16_u16(ld_u16(b));
            VJ_EACH_TOKEN(u, {
                const X8 x = ld_x8_buf_s(rq, 32u * s, slot * k.mid_stride);
                uint32_t lo4 = 0x0F0F0F0Fu;
                VJ_OPAQUE_S(lo4);
                int32_t d = 0;
                d = sdot4(w.x & lo4, x.a0, d); d = sdot4(w.y & lo4, x.a1, d);
                d = sdot4(w.z & lo4, x.a2, d); d = sdot4(w.w & lo4, x.a3, d);
                d = sdot4((w.x >> 4) & lo4, x.a4, d); d = sdot4((w.y >> 4) & lo4, x.a5, d);
                d = sdot4((w.z >> 4) & lo4, x.a6, d); d = sdot4((w.w >> 4) & lo4, x.a7, d);
                const uint32_t xs = buf_b32(rqd, 4u * s, 4u * (slot * k.mid_d_stride));
                acc += ds * __uint_as_float(xs) * float(d - 8 * sum32(x));
            })
        }
    }
}

// One routed down row of expert u.e for every served token; lane 0 of the 8-lane group calls put(slot, sum) for each.
template <uint32_t TY, typename Put>
__device__ __forceinline__ void down_row_m(const VjLingKqDownArgs& k, const Union4& u, uint32_t row, uint32_t lane,
                                           const Put& put) {
    const __amdgpu_buffer_rsrc_t rq = make_srd(reinterpret_cast<uint64_t>(k.mid_q8));
    const __amdgpu_buffer_rsrc_t rqd = make_srd(reinterpret_cast<uint64_t>(k.mid_d));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if constexpr (TY == 12u || TY == 13u) {
        const uint64_t wva = reinterpret_cast<uint64_t>(k.w) + uint64_t(uint32_t(u.e)) * k.expert_stride +
                             k.k_off_bytes;
        const __amdgpu_buffer_rsrc_t rw = make_srd(wva);
        const uint32_t rowoff = __umul24(row, k.row_bytes_full);
        down_kq_m<TY>(k, rw, rowoff, rq, rqd, lane, u, a0, a1, a2, a3);
    } else {
        const uint8_t* rowp = reinterpret_cast<const uint8_t*>(k.w) + uint64_t(uint32_t(u.e)) * k.expert_stride +
                              uint64_t(row) * k.row_bytes_full + k.k_off_bytes;
        down_other_m<TY>(k, rowp, rq, rqd, lane, u, a0, a1, a2, a3);
    }
    VJ_EACH_TOKEN(u, {
        (void)m;
        acc += kq_xor_f32<1>(acc);
        acc += kq_xor_f32<2>(acc);
        acc += kq_xor_f32<4>(acc);
        if (lane == 0u) put(slot, acc);
    })
}

template <uint32_t TY>
__device__ __forceinline__ void down_m_body(const VjLingKqDownMArgs& a) {
    const VjLingKqDownArgs& k = a.b;
    const uint32_t lane = threadIdx.x & 7u, pair = blockIdx.y;
    const uint32_t row = blockIdx.x * kRowsDown + (threadIdx.x >> 3);
    if (pair >= a.M * k.nslots) return;
    Union4 u;
    if (!expert_union(k.ids, k.nslots, a.M, pair, &u)) return;
    if (row >= k.d_model) return;
    down_row_m<TY>(k, u, row, lane, [&] __device__ (uint32_t slot, float v) { k.out[uint64_t(slot) * k.d_model + row] = v; });
}

// ---------------------------------------------------------------------------------------------------------
// 6. Routed down + FFN post in one launch, one 1024-thread work-group per AllReduce tile (the M-token form of
//    ffn_post_kq_body in vj_ling_kq_moe.hip):
//      1. SwiGLU -> Q8_1 of every token                                                   (stage_swiglu_m)
//      2. the routed rows of this tile, once per distinct expert, for every token using it  -> LDS
//      3. shared down row for M tokens, then each token's routed outputs in slot order      -> partial
//      4. push / flag / wait / reduce of the tile of all tokens into the block output       (all_reduce_m)
//    Threads only exchange data through LDS + a work-group barrier, except `partial` (glc slc stores, drained before the
//    barrier, read back from L2 by push_tile). No work-group reads what another one writes: no grid barrier, no
//    arrival counter and nothing for a buffer_wbinvl1 to invalidate.
// ---------------------------------------------------------------------------------------------------------
// Bit p is set when routed pair p names the same expert as pair j. `e`: pair `lane`'s expert (-1 past the last pair), one
// value per lane of a full wave; `ej` receives pair j's. Uniform in the wave.
#if defined(VJ_CPU_EMU)
__device__ __forceinline__ uint32_t same_expert(const int32_t* ids, uint32_t np, int32_t, uint32_t j, int32_t* ej) {
    uint32_t mask = 0;
    for (uint32_t p = 0; p < np; ++p) mask |= (ids[p] == ids[j] ? 1u : 0u) << p;
    *ej = ids[j];
    return mask;
}
#else
__device__ __forceinline__ uint32_t same_expert(const int32_t*, uint32_t, int32_t e, uint32_t j, int32_t* ej) {
    *ej = __builtin_amdgcn_readlane(e, j);
    return static_cast<uint32_t>(__builtin_amdgcn_ballot_w64(e == *ej));   // pairs are lanes 0 .. 31
}
#endif

template <bool W4, uint32_t TY>
__device__ __forceinline__ void ffn_post_kq_m_body(const straight::FfnPostKqMArgs& k) {
    namespace st = straight;
    constexpr uint32_t C = st::kMaxFfnInner, kTile = st::kPostKqMaxTile, kMaxPairs = st::kVerifyMaxM * st::kPostKqMaxTopK;
    static_assert(kMaxPairs == 32u, "one routed pair per bit of the expert mask");
    __shared__ uint4    s_q[st::kVerifyMaxM * C / 16u];
    __shared__ float    s_sc[st::kVerifyMaxM * (C / 32u)];
    __shared__ int32_t  s_sx[st::kVerifyMaxM * (C / 32u)];
    __shared__ float    s_ed[kMaxPairs * kTile];           // [routed pair][row of the tile]
    __shared__ uint32_t s_ok;
    const st::FfnPostArgs& a = k.p.post;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, sub = tid & 31u;
    const uint32_t r0 = wg * a.ar.tile_rows;
    if (r0 >= a.rows) return;                              // uniform per work-group
    const uint32_t r1 = (r0 + a.ar.tile_rows < a.rows) ? (r0 + a.ar.tile_rows) : a.rows;

    st::stage_swiglu_m<W4>(a, k.M, tid, s_q, s_sc, s_sx);

    // Work list of the tile: (distinct expert, 8-row block), numbered in the order of each expert's first pair; wave w
    // takes items w, w + 16, ... Every wave walks the list itself in scalar registers: no hand-off, no barrier.
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    {
        const uint32_t n = a.top_k, np = k.M * n, nblk = (r1 - r0 + 7u) >> 3, pl = tid & 63u;
        int32_t e = -1;
        if (pl < np) e = k.p.dn.ids[pl];
        uint32_t item = 0;
#pragma unroll 1
        for (uint32_t j = 0; j < np; ++j) {
            Union4 u;
            const uint32_t mask = same_expert(k.p.dn.ids, np, e, j, &u.e);
            if (mask & ((1u << j) - 1u)) continue;         // an earlier pair named this expert
            const uint32_t ib = ((wave - item) & 15u) << 3;   // nblk <= 8: at most one block per wave and expert
            item += nblk;
            if (ib >= nblk << 3) continue;
            const uint32_t tm = (1u << n) - 1u;            // experts are distinct within a token: one bit per token
            const uint32_t b0 = mask & tm, b1 = mask & (tm << n), b2 = mask & (tm << (2u * n)), b3 = mask & (tm << (3u * n));
            u.s0 = b0 ? static_cast<uint32_t>(__builtin_ctz(b0)) : kNoSlot;
            u.s1 = b1 ? static_cast<uint32_t>(__builtin_ctz(b1)) : kNoSlot;
            u.s2 = b2 ? static_cast<uint32_t>(__builtin_ctz(b2)) : kNoSlot;
            u.s3 = b3 ? static_cast<uint32_t>(__builtin_ctz(b3)) : kNoSlot;
            uint32_t t = tid;                              // keeps the decoder's lane-derived addresses inside the loop
            VJ_OPAQUE(t);
            const uint32_t lane = t & 7u, i = ib + ((t >> 3) & 7u);
            if (r0 + i < r1)
                down_row_m<TY>(k.p.dn, u, r0 + i, lane, [&] __device__ (uint32_t slot, float v) { s_ed[slot * kTile + i] = v; });
        }
    }
    __syncthreads();

    // `dp` is evaluated after the routed-down barrier so its live range never overlaps the K-quant decoder.
    const bool dp = st::direct_push_m(a.ar, r0, r1, k.M);
    for (uint32_t i = tid >> 5; r0 + i < r1; i += st::kVerifyRowsPerWg) {
        const uint32_t inner = a.inner;
        st::Y4 y;
        VJ_WITH_M(k.M, {
            st::dense_row<W4, TM, C>(a.dw, a.ds, r0 + i, inner, s_q, s_sc, s_sx, inner >> 5, sub, y);
            uint32_t j = tid;                              // the combine's addresses are built after the row loop
            VJ_AFTER(j, y.y0);
            j &= 31u;
            if (j < TM) {
                const uint32_t row = __umul24(j, a.rows) + r0 + i;
                const float acc = st::combine_row(y, j, a.top_k, a.wt + __umul24(j, a.top_k),
                                                  s_ed + __umul24(j, a.top_k) * kTile + i, kTile);
                st::ar::stg_f32(a.partial, row, acc);
                if (dp) {
                    // Lane j of the lower (even-row) half-wave exchanges with lane j of the upper (odd-row) half.
                    const float odd = __shfl_xor(acc, 32, 64);
                    if ((tid & 32u) == 0u) st::push_pair_m(a.ar, row, acc, odd);
                }
            }
        });
    }
    if (!dp) {
        st::ar::handoff_drain();
        __syncthreads();
    }
    st::all_reduce_m(a.ar, a.status, k.M, wg, tid, nullptr, &s_ok, dp);   // d.out is the block output
}

}  // namespace vjling

// ---- entry points: the gate / up pairs and down types of vj_ling_kq_moe.hip ------------------------------------------
#define VJ_GU_M(name, G, U)                                                          \
    extern "C" __global__ void __launch_bounds__(256, 6)                              \
    vj_ling_kq_gu_q8_m_##name(vjling::VjLingKqGuQ8MArgs k) { vjling::gu_q8_m_body<G, U>(k); }
VJ_GU_M(1212, 12u, 12u)
VJ_GU_M(1214, 12u, 14u)
VJ_GU_M(1412, 14u, 12u)
VJ_GU_M(1414, 14u, 14u)
VJ_GU_M(0808, 8u, 8u)
VJ_GU_M(0202, 2u, 2u)
#undef VJ_GU_M
#define VJ_DOWN_M(name, T)                                                           \
    extern "C" __global__ void __launch_bounds__(256, 6)                             \
    vj_ling_kq_down_m_##name(vjling::VjLingKqDownMArgs k) { vjling::down_m_body<T>(k); }
VJ_DOWN_M(12, 12u)
VJ_DOWN_M(13, 13u)
VJ_DOWN_M(14, 14u)
VJ_DOWN_M(08, 8u)
VJ_DOWN_M(02, 2u)
#undef VJ_DOWN_M
#define VJ_POST_KQ_M(name, T)                                                        \
    extern "C" __global__ void __launch_bounds__(1024, 1) VJ_VERIFY_VGPR             \
    vj_ling_ffn_post_kq_m_##name(vjling::straight::FfnPostKqMArgs k) { vjling::ffn_post_kq_m_body<false, T>(k); }  \
    extern "C" __global__ void __launch_bounds__(1024, 1) VJ_VERIFY_VGPR             \
    vj_ling_ffn_post_kq_w4_m_##name(vjling::straight::FfnPostKqMArgs k) { vjling::ffn_post_kq_m_body<true, T>(k); }
VJ_POST_KQ_M(12, 12u)
VJ_POST_KQ_M(13, 13u)
VJ_POST_KQ_M(14, 14u)
VJ_POST_KQ_M(08, 8u)
VJ_POST_KQ_M(02, 2u)
#undef VJ_POST_KQ_M
