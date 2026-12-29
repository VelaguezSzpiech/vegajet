// Routed experts gate/up of the batched prefill with INT8 inputs (tested on the CPU as config x8: one step a token over its 1536 inputs, step = max / 127). Formats IQ3_S and IQ4_XS, tiles of 8, 4, 2, 1.
//   vj_hy41_pre_quant_u:       u f32[N][1536] -> in place: 384 words of four INT8, then the step (word 384)
//   vj_hy41_pre_gather_i8:     as vj_hy41_pre_gather_all, but 385 words a token: x [task][word][T]; the stride of a task stays 1536 * T words
//   vj_hy41_pre_up_*_i8_t*:    same arguments, launches and output layout as today's gate/up kernels
#define VJ_EXPERT_LIB
#include "vj_hy41_prefill_expert.hip"
#define VJ_CP(T, p) ((const __attribute__((address_space(4))) T*)(p))
VJ_FI int vj_dot4(uint32_t w, uint32_t x, int c) {
#ifdef VJ_EMU
    for (int i = 0; i < 4; ++i) c += (int)(int8_t)(w >> (8 * i)) * (int)(int8_t)(x >> (8 * i)); return c;
#else
    int r; asm("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(w), "s"(x), "v"(c)); return r;
#endif
}
struct VjQuantArgs { uint64_t u; uint32_t N, pad; };
extern "C" __global__ VJ_WG256 void vj_hy41_pre_quant_u(VjQuantArgs a) {
    __shared__ float top[256];
    if (blockIdx.x >= a.N) return;
    const uint32_t t = threadIdx.x; const uint64_t u = a.u + (uint64_t)blockIdx.x * 1536u * 4u; float v[8]; float m = 0.f;
    // thread t < 192 holds words 2t and 2t + 1, that is columns 8t .. 8t + 7
    if (t < 192u) { const VjF4 p = vj_ld<VjF4>(u + t * 32u), q = vj_ld<VjF4>(u + t * 32u + 16u); v[0]=p.x; v[1]=p.y; v[2]=p.z; v[3]=p.w; v[4]=q.x; v[5]=q.y; v[6]=q.z; v[7]=q.w;
#pragma unroll
        for (int i = 0; i < 8; ++i) m = __builtin_fmaxf(m, __builtin_fabsf(v[i])); }
    top[t] = m; __syncthreads();
#pragma unroll
    for (uint32_t s = 128; s; s >>= 1) { if (t < s) top[t] = __builtin_fmaxf(top[t], top[t + s]); __syncthreads(); }
    const float st = top[0] / 127.f;
    if (t < 192u) { uint32_t w[2] = {0u, 0u};
        if (st > 0.f) {
#pragma unroll
            for (int i = 0; i < 8; ++i) w[i >> 2] |= ((uint32_t)(int)__builtin_rintf(v[i] / st) & 255u) << (8 * (i & 3)); }
        vj_st<VjU2>(u + t * 8u, VjU2{w[0], w[1]}); }
    else if (t == 192u) vj_st<float>(u + 384u * 4u, st);
}
struct VjGatherI8Args { uint64_t u, count, token[4], x[4]; uint32_t N, stride; };
template <int T> VJ_FI void vj_gi8(const VjGatherI8Args& a, uint32_t c, uint32_t task, uint32_t k) {
    const uint64_t tok = a.token[c] + (uint64_t)task * T * 4u, x = a.x[c] + ((uint64_t)task * 1536u + k) * T * 4u; uint32_t v[T];
#pragma unroll
    for (int s = 0; s < T; ++s) { const uint32_t t = vj_ld<uint32_t>(tok + s * 4u); v[s] = t == 0xffffffffu ? 0u : vj_ld<uint32_t>(a.u + ((uint64_t)t * 1536u + k) * 4u); }
    if constexpr (T >= 4) {
#pragma unroll
        for (int s = 0; s < T; s += 4) vj_st<VjU4>(x + s * 4u, VjU4{v[s], v[s + 1], v[s + 2], v[s + 3]}); }
    else if constexpr (T == 2) vj_st<VjU2>(x, VjU2{v[0], v[1]});
    else vj_st<uint32_t>(x, v[0]);
}
extern "C" __global__ VJ_WG256 void vj_hy41_pre_gather_i8(VjGatherI8Args a) {
#ifdef VJ_EMU
    const VjU4 n = vj_ld<VjU4>(a.count);
#else
    const VjU4 n = *VJ_CP(VjU4, a.count);
#endif
    const uint32_t o1 = n.x, o2 = o1 + n.y, o3 = o2 + n.z, tot = o3 + n.w, k = (blockIdx.x & 1u) * 256u + threadIdx.x;
    if (k >= 385u) return;
    for (uint32_t i = blockIdx.x >> 1; i < tot; i += a.stride) {
        if (i < o1) vj_gi8<8>(a, 0, i, k); else if (i < o2) vj_gi8<4>(a, 1, i - o1, k); else if (i < o3) vj_gi8<2>(a, 2, i - o2, k); else vj_gi8<1>(a, 3, i - o3, k);
    }
}
// four signed codes as one word: weights 4Q .. 4Q + 3 of part I
template <int F, int I, int Q> VJ_FI uint32_t vj_i8_codes(const VjIq<F>& b, const uint32_t* lut) {
    if constexpr (F == kF_IQ4XS) return vj_iq4_nib4_v7(b.r[2 + 4 * I + (Q & 3)], Q < 4 ? 0u : 4u);
    else return b.template quad<I, Q>(lut);
}
template <int F, int T, int I, int Q> VJ_FI void vj_i8_quads(const VjIq<F>& b, int* a, float* tot, uint64_t x, const uint32_t* lut) {
    if constexpr (Q < 8) {
        const uint32_t c = vj_i8_codes<F, I, Q>(b, lut); const auto xs = VJ_CP(uint32_t, x) + (8 * I + Q) * T;
#pragma unroll
        for (int t = 0; t < T; ++t) a[t] = vj_dot4(c, xs[t], a[t]);
        if constexpr ((F == kF_IQ2S && Q == 3) || Q == 7) { const float d = vj_db(b, Q == 3 ? 0 : 16);
#pragma unroll
            for (int t = 0; t < T; ++t) { tot[t] = __builtin_fmaf(d, (float)a[t], tot[t]); a[t] = 0; } }
        vj_i8_quads<F, T, I, Q + 1>(b, a, tot, x, lut);
    }
}
template <int F, int T, int I> VJ_FI void vj_i8_parts(VjIq<F>& b, int* a, float* tot, uint64_t x, const uint32_t* lut) {
    if constexpr (I < 8) { b.template part<I>(); vj_i8_quads<F, T, I, 0>(b, a, tot, x, lut); vj_i8_parts<F, T, I + 1>(b, a, tot, x, lut); }
}
template <int F, int T> VJ_FI void vj_i8_up(VjHy41ExpertArgs a) {
    __shared__ __align__(16) uint32_t lut[F == kF_IQ4XS ? 4 : (VjIq<F>::kWords + 3) & ~3];
    if (a.count) {
#ifdef VJ_EMU
        a.n_tasks = vj_ld<uint32_t>(a.count);
#else
        a.n_tasks = *VJ_CP(uint32_t, a.count);
#endif
    }
    const uint32_t per = a.up ? 4u : 2u, tot = a.n_tasks * per;
    if (blockIdx.x >= tot) return;
    if constexpr (F != kF_IQ4XS) vj_lut<F>(lut, a.table);
    for (uint32_t wg = blockIdx.x; wg < tot; wg += a.pad) {
        const uint32_t task = wg / per, loc = wg % per, up = a.up ? loc >> 1 : 0u, row = (loc & 1u) * 256u + threadIdx.x, e = VJ_CP(uint32_t, a.tasks)[task];
        const uint64_t w = (up ? a.up + (uint64_t)e * a.up_stride : a.gate + (uint64_t)e * a.gate_stride) + (uint64_t)row * (6 * VjIq<F>::kBytes), x = a.x + (uint64_t)task * 1536u * T * 4u;
        float acc[T]; int s[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { acc[t] = 0.f; s[t] = 0; }
#pragma nounroll
        for (int b = 0; b < 6; ++b) { VjIq<F> q; q.head(w + (uint64_t)b * VjIq<F>::kBytes); vj_i8_parts<F, T, 0>(q, s, acc, x + (uint64_t)b * 64u * T * 4u, lut); }
        const auto st = VJ_CP(float, x) + 384 * T;
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] *= st[t];
        vj_store<T>((up ? a.y2 : a.y) + ((uint64_t)task * 512u + row) * T * 4u, acc);
    }
}
#define VJ_I8(N, F, T) extern "C" __global__ VJ_WG256 void vj_hy41_pre_up_##N##_i8_t##T(VjHy41ExpertArgs a) { vj_i8_up<F, T>(a); }
#define VJ_I84(N, F) VJ_I8(N, F, 8) VJ_I8(N, F, 4) VJ_I8(N, F, 2) VJ_I8(N, F, 1)
VJ_I84(iq4xs, kF_IQ4XS) VJ_I84(iq3s, kF_IQ3S) VJ_I84(iq3xxs, kF_IQ3XXS) VJ_I84(iq2s, kF_IQ2S) VJ_I84(iq2xxs, kF_IQ2XXS)
