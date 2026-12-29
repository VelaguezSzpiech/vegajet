// Hy4.1 batched prefill, lane pq: routed experts as an even stream. FP32 as in vj_hy41_prefill_expert.hip (same tasks, x, y and block code).
// The work of a launch is a line of tiles: 64 rows x one block of 256 columns x T tokens, tasks one after the other. The number of tasks is known on
// the card only (count), so each wave takes its share of the line there: wave i of W gets tiles [i n / W, (i + 1) n / W). Before, 240 groups took
// 256 rows x 6 blocks at a time: 804 units are 3.35 rounds, and the card waits for the fourth.
// A row block cut between waves: every wave keeps at most two partials (its first and its last row block) in scratch, whoever arrives last adds them
// in the order of the waves. Bits do not depend on timing and nobody waits.
#define VJ_EXPERT_LIB
#include "vj_hy41_prefill_expert.hip"
// scratch: f32[4 gx][2][64][T]; cnt: u32[4 gx][2], zero before the first use and left at zero. grid x = groups of 256 threads
struct VjHy41PqExpertArgs { uint64_t gate, up, tasks, x, y, table, y2, count, scratch, cnt; uint32_t gate_stride, up_stride, n_tasks, waves; };
VJ_FI uint32_t vj_first_lane(uint32_t x) {
#ifdef VJ_EMU
    return x;
#else
    return __builtin_amdgcn_readfirstlane(x);
#endif
}
#ifdef VJ_EMU
#define VJ_FENCE()
#else
#define VJ_FENCE() __builtin_amdgcn_sched_barrier(0)
#endif
// Four codes as they come out of the code book (LDS): the signs are applied one step later, when they are used
struct VjRaw { uint32_t g; uint2 m; };
template <int F, int I, int Q> VJ_FI VjRaw vj_raw(const VjIq<F>& b, const uint32_t* lut) {
    const uint32_t* r = b.r; uint32_t at, sg;
    if constexpr (F == kF_IQ4XS) return {vj_iq4_nib4_v7(r[2 + 4 * I + (Q & 3)], Q < 4 ? 0u : 4u), {0u, 0u}};
    else {
        if constexpr (F == kF_IQ3S) { at = vj_byte<8 * I + Q>(r) | (((r[16 + I / 4] >> (8 * (I & 3) + Q)) & 1u) << 8); sg = (r[18 + I] >> (4 * Q)) & 15u; }
        else if constexpr (F == kF_IQ2S) { at = 2 * (vj_byte<4 * I + (Q >> 1)>(r) | (((r[16 + I / 4] >> (8 * (I & 3) + (Q & 6))) & 3u) << 8)) + (Q & 1); sg = (r[8 + I] >> (4 * Q)) & 15u; }
        else {
            const uint32_t s = ((F == kF_IQ3XXS ? r[16 + I] : r[2 * I + 1]) >> (7 * (Q >> 1))) & 127u; sg = (Q & 1) ? ((s >> 4) | ((__builtin_popcount(s) & 1u) << 3)) : (s & 15u);   // the eighth sign makes the number even
            if constexpr (F == kF_IQ3XXS) at = vj_byte<8 * I + Q>(r); else at = 2 * vj_byte<8 * I + (Q >> 1)>(r) + (Q & 1);
        }
        return {lut[32 + at], *(const uint2*)((const uint8_t*)lut + (sg << 3))};
    }
}
template <int F> VJ_FI uint32_t vj_codes(const VjRaw& w) { if constexpr (F == kF_IQ4XS) return w.g; else return (w.g ^ w.m.x) + w.m.y; }
template <int B> VJ_FI float vj_code(uint32_t c) { return vj_i8<B>(c); }
VJ_FI float vj_code_at(uint32_t c, int k) { return k == 0 ? vj_i8<0>(c) : k == 1 ? vj_i8<1>(c) : k == 2 ? vj_i8<2>(c) : vj_i8<3>(c); }
typedef float VjF16 __attribute__((ext_vector_type(16)));
VJ_FI VjF16 vj_s16(uint64_t p) { return *(const __attribute__((address_space(4))) VjF16*)p; }
// One step = 32 numbers of x = 32 / T columns. The step touches its x first (one wait for everything asked for before), then asks for the x and the code
// book words of the next step, then multiplies. So a wait never meets a load that was only just asked for. Same order of sums as vj_quads.
template <int F, int T> struct VjSteps {
    static constexpr int QS = 8 / T, CS = 32 / T, N = 8 * T;             // fours and columns per step, steps per block
    VjIq<F> q; VjRaw raw[QS]; VjF16 a, e; float sub[T];
    static constexpr bool kBook = F != kF_IQ4XS;                         // IQ4_XS has no code book: its codes are unpacked when they are used
    template <int I, int Q0, int K, int END> VJ_FI void look(const uint32_t* lut) { if constexpr (kBook && K < END) { raw[K] = vj_raw<F, I, Q0 + K>(q, lut); look<I, Q0, K + 1, END>(lut); } }
    template <int I, int Q0, int K> VJ_FI void codes(uint32_t* c, const uint32_t* lut) { if constexpr (K < QS) { if constexpr (kBook) c[K] = vj_codes<F>(raw[K]); else c[K] = vj_raw<F, I, Q0 + K>(q, lut).g; codes<I, Q0, K + 1>(c, lut); } }
    template <int K> VJ_FI void step(uint64_t x, const uint32_t* lut, float* acc) {
        if constexpr (K < N) {
            constexpr int I = K / T, S = K % T;
            if constexpr (S == 0) q.template part<I>();
            uint32_t c[QS];
            codes<I, S * QS, 0>(c, lut);
            VJ_FENCE();
            sub[0] += vj_code_at(c[0], 0) * a[0];
            VJ_FENCE();
            constexpr int HALF = QS == 8 ? 4 : QS;                        // T = 1: the second half of the words later, for the registers
            if constexpr (K + 1 < N) look<(K + 1) / T, ((K + 1) % T) * QS, 0, HALF>(lut);
            VjF16 b, d; if constexpr (K + 1 < N) { const uint64_t nx = x + (K + 1) * 128u; b = vj_s16(nx); d = vj_s16(nx + 64u); }
            VJ_FENCE();
#pragma unroll
            for (int k = 0; k < CS; ++k) {
                if constexpr (K + 1 < N && HALF < QS) if (k == 16) { VJ_FENCE(); look<(K + 1) / T, ((K + 1) % T) * QS, HALF, QS>(lut); VJ_FENCE(); }
#pragma unroll
                for (int t = 0; t < T; ++t) if (k + t) { const int i = k * T + t; sub[t] += vj_code_at(c[k >> 2], k & 3) * (i < 16 ? a[i & 15] : e[i & 15]); }
                if ((k & 3) == 3) {
                    const int Q = S * QS + (k >> 2);
                    if (Q == 7 || (F == kF_IQ2S && Q == 3)) {
                        const float db = vj_db(q, Q == 7 ? 16 : 0);
#pragma unroll
                        for (int t = 0; t < T; ++t) { acc[t] += db * sub[t]; sub[t] = 0.f; }
                    }
                }
            }
            if constexpr (K + 1 < N) { a = b; e = d; }
            step<K + 1>(x, lut, acc);
        }
    }
};
// n blocks of 256 columns of one row
template <int F, int T> VJ_FI void vj_pq_blocks(uint64_t w, uint64_t x, uint32_t n, float* acc, const uint32_t* lut) {
#pragma nounroll
    for (; n; --n) {
        VjSteps<F, T> z; z.a = vj_s16(x); z.e = vj_s16(x + 64u);               // together with the words of the block, which the first step needs anyway
#pragma unroll
        for (int t = 0; t < T; ++t) z.sub[t] = 0.f;
        z.q.head(w); z.template look<0, 0, 0, 8 / T>(lut);
        z.template step<0>(x, lut, acc);
        VJ_FENCE();
        w += VjIq<F>::kBytes; x += 256u * T * 4u;
    }
}
// scalars that are not needed inside the products wait in a vector register, so none has to be spilled there
VJ_FI uint32_t vj_park(uint32_t x) {
#ifndef VJ_EMU
    __asm__ volatile("v_mov_b32_e32 %0, %1" : "=v"(x) : "s"(x));
#endif
    return x;
}
template <int F, int T, bool DOWN, class Args, class Arrive> VJ_FI void vj_pq_expert(Args args, uint32_t n_tasks, uint32_t id, uint32_t lane, const uint32_t* lut, Arrive arrive) {
    constexpr uint32_t B = DOWN ? 2 : 6, cols = B * 256; const uint32_t per = DOWN ? 24 : args().up ? 16 : 8;
    uint32_t t_at, id_at = vj_park(id); const auto tiles = [&] { const auto& a = args(); return (a.count ? *(const __attribute__((address_space(4))) uint32_t*)a.count : a.n_tasks) * (DOWN ? 24u : a.up ? 16u : 8u) * B; };
    { const uint32_t n = n_tasks * per * B, W = args().waves < n ? args().waves : n; if (id >= W) return; t_at = vj_park(id * n / W); }
    for (;;) {
        float acc[T];
#pragma unroll
        for (int i = 0; i < T; ++i) acc[i] = 0.f;
        {
            const uint32_t t = vj_first_lane(t_at), me = vj_first_lane(id_at), n = tiles(), W = args().waves < n ? args().waves : n, t1 = (me + 1) * n / W; if (t >= t1) return;
            const uint32_t r = t / B, o = t - r * B, m = B - o < t1 - t ? B - o : t1 - t, pr = DOWN ? 24 : args().up ? 16 : 8, task = r / pr, q = r - task * pr; const bool up = !DOWN && q >= 8; const uint32_t row = (up ? q - 8 : q) * 64 + lane;
            const auto& a = args(); const uint32_t e = ((const __attribute__((address_space(4))) uint32_t*)a.tasks)[task];
            const uint64_t w = (up ? a.up + (uint64_t)e * a.up_stride : a.gate + (uint64_t)e * a.gate_stride) + (uint64_t)row * (B * VjIq<F>::kBytes) + o * VjIq<F>::kBytes, x = a.x + ((uint64_t)task * cols + o * 256) * T * 4;
            vj_pq_blocks<F, T>(w, x, m, acc, lut);
        }
        const uint32_t t0 = vj_first_lane(t_at), id = vj_first_lane(id_at), n = tiles(), W = args().waves < n ? args().waves : n, t1 = (id + 1) * n / W, r = t0 / B, per = DOWN ? 24 : args().up ? 16 : 8, task = r / per, q = r - task * per; const bool up = !DOWN && q >= 8; const uint32_t row = (up ? q - 8 : q) * 64 + lane;
        t_at = vj_park((r + 1) * B < t1 ? (r + 1) * B : t1);
        const auto& a = args(); const uint32_t f = ((r * B + 1) * W - 1) / n, l = ((r + 1) * B * W - 1) / n;      // first and last wave of this row block
        const auto place = [&](uint32_t i) { return i * 2 + (i * n / W / B == r ? 0u : 1u); };
        if (l != f) {
            vj_store<T>(a.scratch + ((uint64_t)place(id) * 64 + lane) * T * 4, acc);
            if (arrive(a.cnt + place(f) * 4, l - f + 1) != l - f + 1) continue;
#pragma unroll
            for (int i = 0; i < T; ++i) acc[i] = 0.f;
            for (uint32_t p = f; p <= l; ++p) { const uint64_t s = a.scratch + ((uint64_t)place(p) * 64 + lane) * T * 4;
#pragma unroll
                for (int i = 0; i < T; ++i) acc[i] += vj_ld<float>(s + 4 * i); }
        }
        if constexpr (DOWN) {
#pragma unroll
            for (int i = 0; i < T; ++i) vj_st<float>(a.y + (((uint64_t)task * T + i) * 1536 + row) * 4, acc[i]);
        } else vj_store<T>((up ? a.y2 : a.y) + ((uint64_t)task * 512 + row) * T * 4, acc);
    }
}
#ifndef VJ_EMU
template <int F, int T, bool DOWN> VJ_FI void vj_pq_expert_run(const VjHy41PqExpertArgs& a) {
    typedef const __attribute__((address_space(4))) VjHy41PqExpertArgs* P; const P ka = (P)__builtin_amdgcn_kernarg_segment_ptr();
    __shared__ __align__(16) uint32_t lut[F == kF_IQ4XS ? 4 : (VjIq<F>::kWords + 3) & ~3];
    const uint32_t n = a.count ? *(const __attribute__((address_space(4))) uint32_t*)a.count : a.n_tasks; if (!n) return;
    if constexpr (F != kF_IQ4XS) vj_lut<F>(lut, a.table);
    vj_pq_expert<F, T, DOWN>([ka]() -> const VjHy41PqExpertArgs& { P p = ka; __asm__ volatile("" : "+s"(p)); return *(const VjHy41PqExpertArgs*)p; }, n, blockIdx.x * 4 + vj_first_lane(threadIdx.x >> 6), threadIdx.x & 63, lut, [](uint64_t p, uint32_t parts) {
        auto* c = (__attribute__((address_space(1))) uint32_t*)p; uint32_t k = 0;             // one wave: its own stores are finished by the release
        if ((threadIdx.x & 63) == 0) { k = __hip_atomic_fetch_add(c, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u; if (k == parts) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
        return vj_first_lane(k);
    });
}
#define VJ_PQ_UP(N, F, T) extern "C" __global__ VJ_WG256 void vj_hy41_pq_up_##N##_t##T(VjHy41PqExpertArgs a) { vj_pq_expert_run<F, T, false>(a); }
#define VJ_PQ_DN(N, F, T) extern "C" __global__ VJ_WG256 void vj_hy41_pq_down_##N##_t##T(VjHy41PqExpertArgs a) { vj_pq_expert_run<F, T, true>(a); }
#define VJ_PQ4(M, N, F) M(N, F, 8) M(N, F, 4) M(N, F, 2) M(N, F, 1)
VJ_PQ4(VJ_PQ_UP, iq4xs, kF_IQ4XS) VJ_PQ4(VJ_PQ_UP, iq3s, kF_IQ3S) VJ_PQ4(VJ_PQ_UP, iq3xxs, kF_IQ3XXS) VJ_PQ4(VJ_PQ_UP, iq2s, kF_IQ2S) VJ_PQ4(VJ_PQ_UP, iq2xxs, kF_IQ2XXS)
VJ_PQ4(VJ_PQ_DN, iq4xs, kF_IQ4XS) VJ_PQ4(VJ_PQ_DN, iq3s, kF_IQ3S) VJ_PQ4(VJ_PQ_DN, iq3xxs, kF_IQ3XXS)
#endif
