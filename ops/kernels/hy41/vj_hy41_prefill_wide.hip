// Routed experts of the batched prefill, the four formats with code books (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XXS), tiles of 8, 4, 2, 1 tokens (switch off by default).
// Same tiles, layouts, arguments, launches and order of every sum as vj_hy41_pre_{up,down}_*_v7_t*, so the same bits. Different: x is read 16 words at a time,
// two or four reads in flight, and the codes are unpacked while they come (today: 8 words or fewer, one read in flight, a wait after every 8 products).
// Own module: the audited expert module keeps its bytes.
#define VJ_EXPERT_LIB
#include "vj_hy41_prefill_expert.hip"
#ifdef VJ_EMU
#define VJ_WIDE_STOP
#else
#define VJ_WIDE_STOP __builtin_amdgcn_sched_barrier(0)
#endif
// four weights (code c, columns 4Q..4Q+3 of the part) times T tokens; v[k]: words 16k.. of this part's x
template <int T, int Q> VJ_FI void vj_wide_mac(uint32_t c, float* sub, const VjExpF16* v, int first) {
    constexpr int at = 4 * Q * T;
    vj_mac_at_v7<T>(sub, vj_i8<0>(c), v[at / 16 - first], at % 16);
    vj_mac_at_v7<T>(sub, vj_i8<1>(c), v[(at + T) / 16 - first], (at + T) % 16);
    vj_mac_at_v7<T>(sub, vj_i8<2>(c), v[(at + 2 * T) / 16 - first], (at + 2 * T) % 16);
    vj_mac_at_v7<T>(sub, vj_i8<3>(c), v[(at + 3 * T) / 16 - first], (at + 3 * T) % 16);
}
template <int F, int T, int I, int Q> VJ_FI void vj_wide_fold(const VjIq<F>& b, float* tot, float* sub) {
    VjAccBuf<false> none;
    if constexpr (F == kF_IQ2S && Q == 3) vj_fold<T, false>(b.db, tot, sub, &none);
    if constexpr (Q == 7) vj_fold<T, false>(vj_db(b, 16), tot, sub, &none);
}
// S quads after one group of two reads: 1 at 8 tokens, 2 at 4, 4 at 2, 8 at 1 token; there the codes come in two halves, for the registers
template <int F, int T, int I, int Q, int S, int K> VJ_FI void vj_wide_codes(const VjIq<F>& b, const uint32_t* lut, uint32_t* c) {
    if constexpr (K < S) { c[K] = b.template quad<I, Q + K>(lut); vj_wide_codes<F, T, I, Q, S, K + 1>(b, lut, c); }
}
template <int F, int T, int I, int Q, int S, int K> VJ_FI void vj_wide_sums(const VjIq<F>& b, const uint32_t* c, float* tot, float* sub, const VjExpF16* v) {
    if constexpr (K < S) {
        vj_wide_mac<T, Q + K>(c[K], sub, v, 4 * Q * T / 16); vj_wide_fold<F, T, I, Q + K>(b, tot, sub);
        vj_wide_sums<F, T, I, Q, S, K + 1>(b, c, tot, sub, v);
    }
}
template <int F, int T, int I, int Q> VJ_FI void vj_wide_quads(const VjIq<F>& b, float* sub, uint64_t x, const uint32_t* lut, float* tot) {
    if constexpr (Q < 8) {
        constexpr int S = 8 / T, H = T == 1 ? 4 : S;
        VjExpF16 v[2]; uint32_t c[H];
#pragma unroll
        for (int k = 0; k < 2; ++k) v[k] = ((VjExpF16Ptr)(x + (uint64_t)(4 * Q * T) * 4u))[k];
        vj_wide_codes<F, T, I, Q, H, 0>(b, lut, c);
        VJ_WIDE_STOP;
        vj_wide_sums<F, T, I, Q, H, 0>(b, c, tot, sub, v);
        if constexpr (H < S) {
            VJ_WIDE_STOP;
            vj_wide_codes<F, T, I, Q + H, H, 0>(b, lut, c);
            VJ_WIDE_STOP;
            vj_wide_sums<F, T, I, Q + H, H, 0>(b, c, tot, sub, v + 4 * H * T / 16);
        }
        vj_wide_quads<F, T, I, Q + S>(b, sub, x, lut, tot);
    }
}
template <int F, int T, int I> VJ_FI void vj_wide_parts(VjIq<F>& b, float* sub, uint64_t x, const uint32_t* lut, float* tot) {
    if constexpr (I < 8) { b.template part<I>(); vj_wide_quads<F, T, I, 0>(b, sub, x + (uint64_t)I * 32u * T * 4u, lut, tot); vj_wide_parts<F, T, I + 1>(b, sub, x, lut, tot); }
}
template <int F, int T, int BLOCKS> VJ_FI void vj_wide_row(uint64_t w, float* acc, uint64_t x, const uint32_t* lut) {
    float sub[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sub[t] = acc[t] = 0.f;
#pragma nounroll
    for (int b = 0; b < BLOCKS; ++b) { VjIq<F> q; q.head(w + (uint64_t)b * VjIq<F>::kBytes); vj_wide_parts<F, T, 0>(q, sub, x + (uint64_t)b * 256u * T * 4u, lut, acc); }
}
VJ_FI void vj_wide_count(VjHy41ExpertArgs& a) {
#ifdef VJ_EMU
    if (a.count) a.n_tasks = vj_ld<uint32_t>(a.count);
#else
    if (a.count) a.n_tasks = *(const __attribute__((address_space(4))) uint32_t*)a.count;
#endif
}
template <int F, int T> VJ_FI void vj_wide_up(VjHy41ExpertArgs a) {
    __shared__ __align__(16) uint32_t lut[(VjIq<F>::kWords + 3) & ~3];
    vj_wide_count(a);
    const uint32_t per = a.up ? 4u : 2u, tot = a.n_tasks * per, stride = a.pad;
    if (blockIdx.x >= tot) return;
    vj_lut<F>(lut, a.table);
    for (uint32_t wg = blockIdx.x; wg < tot; wg += stride) {
        const uint32_t task = wg / per, loc = wg % per, up = a.up ? (loc >> 1) : 0u, row = (loc & 1u) * 256u + threadIdx.x;
        const uint32_t e = ((const __attribute__((address_space(4))) uint32_t*)a.tasks)[task];
        float acc[T];
        vj_wide_row<F, T, 6>((up ? a.up + (uint64_t)e * a.up_stride : a.gate + (uint64_t)e * a.gate_stride) + (uint64_t)row * (6 * VjIq<F>::kBytes), acc, a.x + (uint64_t)task * 1536u * T * 4u, lut);
        vj_store<T>((up ? a.y2 : a.y) + ((uint64_t)task * 512u + row) * T * 4u, acc);
    }
}
template <int F, int T> VJ_FI void vj_wide_down(VjHy41ExpertArgs a) {
    __shared__ __align__(16) uint32_t lut[(VjIq<F>::kWords + 3) & ~3];
    vj_wide_count(a);
    const uint32_t tot = a.n_tasks * 6u, stride = a.pad;
    if (blockIdx.x >= tot) return;
    vj_lut<F>(lut, a.table);
    for (uint32_t wg = blockIdx.x; wg < tot; wg += stride) {
        const uint32_t task = wg / 6u, row = (wg % 6u) * 256u + threadIdx.x;
        const uint32_t e = ((const __attribute__((address_space(4))) uint32_t*)a.tasks)[task];
        float acc[T];
        vj_wide_row<F, T, 2>(a.gate + (uint64_t)e * a.gate_stride + (uint64_t)row * (2 * VjIq<F>::kBytes), acc, a.x + (uint64_t)task * 512u * T * 4u, lut);
#pragma unroll
        for (int t = 0; t < T; ++t) vj_st<float>(a.y + (((uint64_t)task * T + t) * 1536u + row) * 4u, acc[t]);
    }
}
#ifndef VJ_WIDE_LIB
#define VJ_WU(N, F, T) extern "C" __global__ VJ_WG256 void vj_hy41_pre_up_##N##_v9_t##T(VjHy41ExpertArgs a) { vj_wide_up<F, T>(a); }
#define VJ_WD(N, F, T) extern "C" __global__ VJ_WG256 void vj_hy41_pre_down_##N##_v9_t##T(VjHy41ExpertArgs a) { vj_wide_down<F, T>(a); }
#define VJ_W4(M, N, F) M(N, F, 8) M(N, F, 4) M(N, F, 2) M(N, F, 1)
VJ_W4(VJ_WU, iq3s, kF_IQ3S) VJ_W4(VJ_WU, iq3xxs, kF_IQ3XXS) VJ_W4(VJ_WU, iq2s, kF_IQ2S) VJ_W4(VJ_WU, iq2xxs, kF_IQ2XXS)
VJ_W4(VJ_WD, iq3s, kF_IQ3S) VJ_W4(VJ_WD, iq3xxs, kF_IQ3XXS)
#endif
