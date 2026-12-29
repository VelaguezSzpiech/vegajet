// Hy4.1 batched prefill: routed experts, FP32. A task is one expert with up to T of its tokens. One wave = 64 rows, every weight is unpacked once
// and multiplied with T tokens from SGPRs.
//   up:   x [task][1536][T]  ->  gate: y [task][512][T], up: y2 [task][512][T] (vj_hy41_pre_act makes a = silu(min(g, 10)) * clamp(v, -10, 10))
//   down: a [task][512][T]   ->  d [task][T][1536]
// Weights are the ggml blocks of the file ([expert][row][blocks]). The 64 lanes read 64 different rows, and the L2 does not hold the rows of all
// waves in flight: every separate read of a block costs whole 64 byte lines of HBM again (MEASURED: 2,000 us per read instruction and 32 weights for
// 512 tasks). So a block of 66 to 136 bytes is read whole, in one clause, before its first use.
#include "vj_hy41_prefill_common.hiph"
#define VJ_WG256 __attribute__((amdgpu_flat_work_group_size(256, 256)))
#define VJ_FI __device__ __forceinline__
template <int T> struct VjVecT { typedef float V __attribute__((ext_vector_type(T))); };
struct VjHy41ExpertArgs {
    uint64_t gate, up;      // up: gate and up base, 0 = only gate; down: gate = down base
    uint64_t tasks;         // u32[n_tasks], expert of the task
    uint64_t x, y, table;   // table: hy41_prefill_tables.hpp of the format
    uint64_t y2;            // products of the up matrix
    uint64_t count;         // u32*, number of tasks written by the plan kernel; 0 = n_tasks holds it. Groups beyond it end at once
    uint32_t gate_stride, up_stride, n_tasks, pad;
};
// Formats: bytes per 256 weights, words of code book in LDS, head = read the block, part<I> = scale and bits of 32 weights, quad<Q> = four signed codes
enum { kF_IQ2XXS = 16, kF_IQ3XXS = 18, kF_IQ3S = 21, kF_IQ2S = 22, kF_IQ4XS = 23 };
template <int F> struct VjIq;
VJ_FI uint32_t vj_sign4(uint32_t grid, uint32_t nibble8, const uint32_t* lut) {   // nibble8 = sign bits * 8 (byte offset of the pair)
    const uint2 m = *(const uint2*)((const uint8_t*)lut + nibble8);
    return (grid ^ m.x) + m.y;                                                      // v_xad: negate the marked bytes; codes are never 0
}
template <int N> VJ_FI void vj_words(uint64_t p, uint32_t* w) {   // exactly N words
#pragma unroll
    for (int i = 0; i + 4 <= N; i += 4) { const VjU4 q = vj_ld<VjU4>(p + 4 * i); w[i] = q.x; w[i + 1] = q.y; w[i + 2] = q.z; w[i + 3] = q.w; }
    if constexpr (N & 2) { const VjU2 q = vj_ld<VjU2>(p + 4 * (N & ~3)); w[N & ~3] = q.x; w[(N & ~3) + 1] = q.y; }
    if constexpr (N & 1) w[N - 1] = vj_ld<uint32_t>(p + 4 * (N - 1));
}
template <int B> VJ_FI uint32_t vj_byte(const uint32_t* w) { return (w[B >> 2] >> (8 * (B & 3))) & 255u; }
template <> struct VjIq<kF_IQ4XS> {     // fp16 d | u16 high bits | u32 low bits | 8 x 16 bytes
    static constexpr int kBytes = 136, kWords = 512;
    uint32_t r[34]; float db;
    VJ_FI void head(uint64_t p) { vj_words<34>(p, r); }
    VJ_FI void head_half(uint64_t p, int half) {
        if (half == 0) { vj_words<18>(p, r); }
        else {
            r[0] = (r[0] & 0xffffu) | ((r[0] >> 8) & 0x00ff0000u);
            r[1] >>= 16;
            vj_words<16>(p + 72, r + 2);
        }
    }
    template <int I> VJ_FI void part() { const uint32_t s = ((r[1] >> (4 * I)) & 15u) | (((r[0] >> (16 + 2 * I)) & 3u) << 4); db = vj_h2f(r[0]) * (float)((int)s - 32); }
};
// the others: fp16 d, then r = words from byte 2 on
template <> struct VjIq<kF_IQ3S> {      // r: 16 codes, 2 high bits, 8 signs, 1 scales
    static constexpr int kBytes = 110, kWords = 32 + 512;
    uint32_t d, r[27]; float db;
    VJ_FI void head(uint64_t p) { d = vj_ld<uint16_t>(p); vj_words<27>(p + 2, r); }
    VJ_FI void head_half(uint64_t p, int half) {
        if (half == 0) {
            d = vj_ld<uint16_t>(p);
            vj_words<8>(p + 2, r);
            r[16] = vj_ld<uint32_t>(p + 66);
            vj_words<4>(p + 74, r + 18);
            r[26] = vj_ld<uint32_t>(p + 106);
        } else {
            vj_words<8>(p + 34, r);
            r[16] = vj_ld<uint32_t>(p + 70);
            vj_words<4>(p + 90, r + 18);
            r[26] >>= 16;
        }
    }
    template <int I> VJ_FI void part() { db = vj_h2f(d) * (float)(1u + 2u * ((r[26] >> (4 * I)) & 15u)); }
    template <int I, int Q> VJ_FI uint32_t quad(const uint32_t* lut) const {
        const uint32_t g = vj_byte<8 * I + Q>(r) | (((r[16 + I / 4] >> (8 * (I & 3) + Q)) & 1u) << 8);
        return vj_sign4(lut[32 + g], ((r[18 + I] >> (4 * Q)) & 15u) << 3, lut);
    }
};
template <> struct VjIq<kF_IQ3XXS> {    // r: 16 codes, 8 signs and scale
    static constexpr int kBytes = 98, kWords = 32 + 256;
    uint32_t d, r[24]; float db;
    VJ_FI void head(uint64_t p) { d = vj_ld<uint16_t>(p); vj_words<24>(p + 2, r); }
    template <int I> VJ_FI void part() { db = vj_h2f(d) * (0.5f + (float)(r[16 + I] >> 28)) * 0.5f; }
    template <int I, int Q> VJ_FI uint32_t quad(const uint32_t* lut) const {
        const uint32_t s = (r[16 + I] >> (7 * (Q >> 1))) & 127u;
        return vj_sign4(lut[32 + vj_byte<8 * I + Q>(r)], ((Q & 1) ? ((s >> 4) | ((__builtin_popcount(s) & 1u) << 3)) : (s & 15u)) << 3, lut);   // the eighth sign makes the number even
    }
};
template <> struct VjIq<kF_IQ2XXS> {    // r: 8 x (codes, signs and scale)
    static constexpr int kBytes = 66, kWords = 32 + 512;
    uint32_t d, r[16]; float db;
    VJ_FI void head(uint64_t p) { d = vj_ld<uint16_t>(p); vj_words<16>(p + 2, r); }
    template <int I> VJ_FI void part() { db = vj_h2f(d) * (0.5f + (float)(r[2 * I + 1] >> 28)) * 0.25f; }
    template <int I, int Q> VJ_FI uint32_t quad(const uint32_t* lut) const {
        const uint32_t g = vj_byte<8 * I + (Q >> 1)>(r), s = (r[2 * I + 1] >> (7 * (Q >> 1))) & 127u;
        return vj_sign4(lut[32 + 2 * g + (Q & 1)], ((Q & 1) ? ((s >> 4) | ((__builtin_popcount(s) & 1u) << 3)) : (s & 15u)) << 3, lut);
    }
};
template <> struct VjIq<kF_IQ2S> {      // r: 8 codes, 8 signs, 2 high bits, 2 scales
    static constexpr int kBytes = 82, kWords = 32 + 2048;
    uint32_t d, r[20]; float db, db2;
    VJ_FI void head(uint64_t p) { d = vj_ld<uint16_t>(p); vj_words<20>(p + 2, r); }
    template <int I> VJ_FI void part() { const uint32_t s = vj_byte<72 + I>(r); const float f = vj_h2f(d); db = f * (0.5f + (float)(s & 15u)) * 0.25f; db2 = f * (0.5f + (float)(s >> 4)) * 0.25f; }
    template <int I, int Q> VJ_FI uint32_t quad(const uint32_t* lut) const {
        const uint32_t g = vj_byte<4 * I + (Q >> 1)>(r) | (((r[16 + I / 4] >> (8 * (I & 3) + (Q & 6))) & 3u) << 8);
        return vj_sign4(lut[32 + 2 * g + (Q & 1)], ((r[8 + I] >> (4 * Q)) & 15u) << 3, lut);
    }
};
template <int F> VJ_FI float vj_db(const VjIq<F>& b, int k) { if constexpr (F == kF_IQ2S) return k < 16 ? b.db : b.db2; else return b.db; }

// x column k of the block, T tokens, uniform address -> SGPRs
template <int T> VJ_FI typename VjVecT<T>::V vj_x(uint64_t x, int k) { return *(const __attribute__((address_space(4))) typename VjVecT<T>::V*)(x + (uint64_t)k * T * 4); }
template <int T> VJ_FI void vj_mac(float* a, float w, typename VjVecT<T>::V x) {
#pragma unroll
    for (int t = 0; t < T; ++t) a[t] += w * x[t];
}
template <int F, int T> constexpr bool vj_use_lds_acc() {
    return T == 16 && (F == kF_IQ4XS || F == kF_IQ3S || F == kF_IQ3XXS);
}
template <bool USE> struct VjAccBuf { float v[1]; };
template <> struct VjAccBuf<true> { float v[16][256]; };
// tot += scale * sub, sub = 0
template <int T, bool LDS_ACC> VJ_FI void vj_fold(float d, float* tot, float* sub, VjAccBuf<LDS_ACC>* ab) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if constexpr (LDS_ACC) ab->v[t][threadIdx.x] += d * sub[t];
        else tot[t] += d * sub[t];
        sub[t] = 0.f;
    }
}
// 32 weights, part I of the block: plain sums of code * x, then the scale. Short sums also keep relL2 below 1e-6.
template <int F, int T, int I, int Q, bool LDS_ACC> VJ_FI void vj_quads(const VjIq<F>& b, float* sub, uint64_t x, const uint32_t* lut, float* tot, VjAccBuf<LDS_ACC>* ab) {
    if constexpr (F == kF_IQ4XS) {
        if constexpr (Q < 16) {
#ifndef VJ_EMU
            if constexpr (T == 16) __builtin_amdgcn_sched_barrier(0);
#endif
            const float2 v = *(const float2*)((const uint8_t*)lut + (vj_byte<8 + 16 * I + Q>(b.r) << 3));
            vj_mac<T>(sub, v.x, vj_x<T>(x, Q)); vj_mac<T>(sub, v.y, vj_x<T>(x, Q + 16));
            vj_quads<F, T, I, Q + 1>(b, sub, x, lut, tot, ab);
        } else vj_fold<T>(b.db, tot, sub, ab);
    } else if constexpr (Q < 8) {
#ifndef VJ_EMU
        if constexpr (T == 16 && F == kF_IQ3S) __builtin_amdgcn_sched_barrier(0);
#endif
        const uint32_t c = b.template quad<I, Q>(lut);
        vj_mac<T>(sub, vj_i8<0>(c), vj_x<T>(x, 4 * Q)); vj_mac<T>(sub, vj_i8<1>(c), vj_x<T>(x, 4 * Q + 1)); vj_mac<T>(sub, vj_i8<2>(c), vj_x<T>(x, 4 * Q + 2)); vj_mac<T>(sub, vj_i8<3>(c), vj_x<T>(x, 4 * Q + 3));
        if constexpr (F == kF_IQ2S && Q == 3) vj_fold<T>(b.db, tot, sub, ab);
        if constexpr (Q == 7) vj_fold<T>(vj_db(b, 16), tot, sub, ab);
        vj_quads<F, T, I, Q + 1>(b, sub, x, lut, tot, ab);
    }
}
template <int F, int T, int I, bool LDS_ACC> VJ_FI void vj_parts(VjIq<F>& b, float* sub, uint64_t x, const uint32_t* lut, float* tot, VjAccBuf<LDS_ACC>* ab) {
    if constexpr (I < (T == 16 ? 4 : 8)) { b.template part<I>(); vj_quads<F, T, I, 0>(b, sub, x + (uint64_t)I * 32 * T * 4, lut, tot, ab); vj_parts<F, T, I + 1>(b, sub, x, lut, tot, ab); }
}
// Keep the T16 loop below 24 KiB without rereading the block. The second
// iteration decodes parts 4..7 using the same fixed indices as parts 0..3.
template <int F> VJ_FI void vj_second_half(VjIq<F>& q) {
    if constexpr (F == kF_IQ4XS) {
        q.r[0] = (q.r[0] & 0xffffu) | ((q.r[0] >> 8) & 0x00ff0000u);
        q.r[1] >>= 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) q.r[2 + i] = q.r[18 + i];
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) q.r[i] = q.r[i + 8];
    if constexpr (F == kF_IQ3XXS) {
#pragma unroll
        for (int i = 0; i < 4; ++i) q.r[16 + i] = q.r[20 + i];
    } else if constexpr (F == kF_IQ3S) {
        q.r[16] = q.r[17]; q.r[26] >>= 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) q.r[18 + i] = q.r[22 + i];
    }
}
template <> VJ_FI void vj_second_half(VjIq<kF_IQ2S>& q) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { q.r[i] = q.r[i + 4]; q.r[8 + i] = q.r[12 + i]; }
    q.r[16] = q.r[17]; q.r[18] = q.r[19];
}
template <int F, int T, int BLOCKS, bool LDS_ACC> VJ_FI void vj_row(uint64_t w, float* acc, uint64_t x, const uint32_t* lut, VjAccBuf<LDS_ACC>* ab) {
    float sub[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        sub[t] = 0.f;
        if constexpr (LDS_ACC) ab->v[t][threadIdx.x] = 0.f;
        else acc[t] = 0.f;
    }
#pragma nounroll
    for (int b = 0; b < BLOCKS; ++b) {
        const uint64_t bp = w + b * VjIq<F>::kBytes;
        const uint64_t base = x + (uint64_t)b * 256 * T * 4;
        if constexpr (T == 16 && (F == kF_IQ4XS || F == kF_IQ3S)) {
            VjIq<F> q;
#pragma nounroll
            for (int half = 0; half < 2; ++half) {
                q.head_half(bp, half);
                vj_parts<F, T, 0>(q, sub, base + half * 128 * T * 4, lut, acc, ab);
            }
        } else {
            VjIq<F> q; q.head(bp);
            if constexpr (T == 16) {
#pragma nounroll
                for (int half = 0; half < 2; ++half) {
                    vj_parts<F, T, 0>(q, sub, base + half * 128 * T * 4, lut, acc, ab);
                    vj_second_half(q);
                }
            } else vj_parts<F, T, 0>(q, sub, base, lut, acc, ab);
        }
    }
    if constexpr (LDS_ACC) {
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = ab->v[t][threadIdx.x];
    }
}
template <int F, int T, int BLOCKS> VJ_FI void vj_row(uint64_t w, float* acc, uint64_t x, const uint32_t* lut) {
    VjAccBuf<false> dummy;
    vj_row<F, T, BLOCKS, false>(w, acc, x, lut, &dummy);
}
template <int F> VJ_FI void vj_lut(uint32_t* lut, uint64_t table) {
    constexpr int W = VjIq<F>::kWords;
#ifdef VJ_EMU
    for (int i = 0; i < W; i += 4) { const VjU4 q = vj_ld<VjU4>(table + (uint64_t)i * 4); lut[i] = q.x; lut[i + 1] = q.y; lut[i + 2] = q.z; lut[i + 3] = q.w; }
#else
#pragma unroll
    for (int i = threadIdx.x * 4; i < W; i += 1024) { const VjU4 q = vj_ld<VjU4>(table + (uint64_t)i * 4); lut[i] = q.x; lut[i + 1] = q.y; lut[i + 2] = q.z; lut[i + 3] = q.w; }
#endif
    __syncthreads();
}
template <int T> VJ_FI void vj_store(uint64_t y, const float* v) {
    if constexpr (T < 4) {
#pragma unroll
        for (int t = 0; t < T; ++t) vj_st<float>(y + 4 * t, v[t]);
    } else
#pragma unroll
    for (int t = 0; t < T; t += 4) vj_st<VjF4>(y + 4 * t, VjF4{v[t], v[t + 1], v[t + 2], v[t + 3]});
}
// grid: x = 4 * tasks (task * 4 + matrix * 2 + half of the rows), 2 * tasks if up = 0; down: 6 * tasks
template <int F, int T> VJ_FI void vj_up(const VjHy41ExpertArgs& a) {
    __shared__ __align__(16) uint32_t lut[(VjIq<F>::kWords + 3) & ~3];
    __shared__ VjAccBuf<vj_use_lds_acc<F, T>()> acc_lds;
    const uint32_t task = blockIdx.x >> (a.up ? 2 : 1), up = a.up ? (blockIdx.x >> 1) & 1 : 0, row = (blockIdx.x & 1) * 256 + threadIdx.x;
    if (task >= a.n_tasks) return;
    vj_lut<F>(lut, a.table);
    const uint32_t e = ((const __attribute__((address_space(4))) uint32_t*)a.tasks)[task]; float acc[T];
    vj_row<F, T, 6>((up ? a.up + (uint64_t)e * a.up_stride : a.gate + (uint64_t)e * a.gate_stride) + row * (6 * VjIq<F>::kBytes), acc, a.x + (uint64_t)task * 1536 * T * 4, lut, &acc_lds);
    vj_store<T>((up ? a.y2 : a.y) + ((uint64_t)task * 512 + row) * T * 4, acc);
}
template <int F, int T> VJ_FI void vj_down(const VjHy41ExpertArgs& a) {
    __shared__ __align__(16) uint32_t lut[(VjIq<F>::kWords + 3) & ~3];
    __shared__ VjAccBuf<vj_use_lds_acc<F, T>()> acc_lds;
    const uint32_t task = blockIdx.x / 6, row = (blockIdx.x % 6) * 256 + threadIdx.x;
    if (task >= a.n_tasks) return;
    vj_lut<F>(lut, a.table);
    const uint32_t e = ((const __attribute__((address_space(4))) uint32_t*)a.tasks)[task];
    float acc[T]; vj_row<F, T, 2>(a.gate + (uint64_t)e * a.gate_stride + row * (2 * VjIq<F>::kBytes), acc, a.x + (uint64_t)task * 512 * T * 4, lut, &acc_lds);
#pragma unroll
    for (int t = 0; t < T; ++t) vj_st<float>(a.y + (((uint64_t)task * T + t) * 1536 + row) * 4, acc[t]);   // token after token: 64 lanes fill 256 bytes, combine reads rows in a line
}
#ifndef VJ_EXPERT_LIB
#define VJ_COUNT(a) if (a.count) a.n_tasks = *(const __attribute__((address_space(4))) uint32_t*)a.count
#define VJ_UP(N, F, T) extern "C" __global__ VJ_WG256 void vj_hy41_pre_up_##N##_t##T(VjHy41ExpertArgs a) { VJ_COUNT(a); vj_up<F, T>(a); }
#define VJ_DN(N, F, T) extern "C" __global__ VJ_WG256 void vj_hy41_pre_down_##N##_t##T(VjHy41ExpertArgs a) { VJ_COUNT(a); vj_down<F, T>(a); }
#define VJ_ALLT(M, N, F) M(N, F, 16) M(N, F, 8) M(N, F, 4) M(N, F, 2) M(N, F, 1)
VJ_ALLT(VJ_UP, iq4xs, kF_IQ4XS) VJ_ALLT(VJ_UP, iq3s, kF_IQ3S) VJ_ALLT(VJ_UP, iq3xxs, kF_IQ3XXS) VJ_ALLT(VJ_UP, iq2s, kF_IQ2S) VJ_ALLT(VJ_UP, iq2xxs, kF_IQ2XXS)
VJ_ALLT(VJ_DN, iq4xs, kF_IQ4XS) VJ_ALLT(VJ_DN, iq3s, kF_IQ3S) VJ_ALLT(VJ_DN, iq3xxs, kF_IQ3XXS)

#endif
// ================ FFN v7: ZERO-LDS batched-s_load IQ4_XS + persistent strided experts (T={8,4,2,1}) ================
typedef float VjExpF16 __attribute__((ext_vector_type(16)));
typedef const __attribute__((address_space(4))) VjExpF16* VjExpF16Ptr;
constexpr uint32_t kIq4V7K0 = 0xbfad9881u, kIq4V7K1 = 0xf6eaddcfu, kIq4V7K2 = 0x26190d01u, kIq4V7K3 = 0x71594535u;

VJ_FI uint32_t vj_perm_u32(uint32_t hi, uint32_t lo, uint32_t sel) {
#ifdef VJ_EMU
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t idx = (sel >> (8 * i)) & 7u;
        const uint32_t b = (idx < 4u ? (lo >> (8 * idx)) : (hi >> (8 * (idx - 4u)))) & 255u;
        out |= b << (8 * i);
    }
    return out;
#else
    return __builtin_amdgcn_perm(hi, lo, sel);
#endif
}
VJ_FI uint32_t vj_iq4_nib4_v7(uint32_t raw, uint32_t shift) {
    const uint32_t sh = raw >> shift;
    const uint32_t sel = sh & 0x07070707u;
    const uint32_t a = vj_perm_u32(kIq4V7K1, kIq4V7K0, sel);
    const uint32_t b = vj_perm_u32(kIq4V7K3, kIq4V7K2, sel);
    const uint32_t m = (sh >> 3) & 0x01010101u;
    const uint32_t mask = (m << 8) - m;
    return (a & ~mask) | (b & mask);
}
template <int T> VJ_FI void vj_mac_at_v7(float* sub, float w, const VjExpF16& xv, int off) {
#pragma unroll
    for (int t = 0; t < T; ++t) sub[t] += w * xv[off + t];
}
template <int T> VJ_FI void vj_iq4_half_v7(uint32_t r0, uint32_t r1, const uint32_t* q, uint64_t x, float* acc) {
    const float d = vj_h2f(r0);
#pragma unroll
    for (int I = 0; I < 4; ++I) {
        const uint32_t s = ((r1 >> (4 * I)) & 15u) | (((r0 >> (16 + 2 * I)) & 3u) << 4);
        const float db = d * (float)((int)s - 32);
        const VjExpF16Ptr xp = (VjExpF16Ptr)(x + (uint64_t)I * 32u * T * 4u);
        float sub[T];
#pragma unroll
        for (int t = 0; t < T; ++t) sub[t] = 0.f;
        if constexpr (T == 8) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t lo = vj_iq4_nib4_v7(q[4 * I + j], 0u);
                const VjExpF16 x0 = xp[2 * j + 0], x1 = xp[2 * j + 1];
#ifndef VJ_EMU
                __builtin_amdgcn_sched_barrier(0);
#endif
                vj_mac_at_v7<8>(sub, vj_i8<0>(lo), x0, 0); vj_mac_at_v7<8>(sub, vj_i8<1>(lo), x0, 8);
                vj_mac_at_v7<8>(sub, vj_i8<2>(lo), x1, 0); vj_mac_at_v7<8>(sub, vj_i8<3>(lo), x1, 8);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t hi = vj_iq4_nib4_v7(q[4 * I + j], 4u);
                const VjExpF16 x0 = xp[8 + 2 * j + 0], x1 = xp[8 + 2 * j + 1];
#ifndef VJ_EMU
                __builtin_amdgcn_sched_barrier(0);
#endif
                vj_mac_at_v7<8>(sub, vj_i8<0>(hi), x0, 0); vj_mac_at_v7<8>(sub, vj_i8<1>(hi), x0, 8);
                vj_mac_at_v7<8>(sub, vj_i8<2>(hi), x1, 0); vj_mac_at_v7<8>(sub, vj_i8<3>(hi), x1, 8);
            }
        } else if constexpr (T == 4) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const VjExpF16 x0 = xp[2 * h + 0], x1 = xp[2 * h + 1];
#ifndef VJ_EMU
                __builtin_amdgcn_sched_barrier(0);
#endif
                const uint32_t lo0 = vj_iq4_nib4_v7(q[4 * I + 2 * h + 0], 0u);
                const uint32_t lo1 = vj_iq4_nib4_v7(q[4 * I + 2 * h + 1], 0u);
                vj_mac_at_v7<4>(sub, vj_i8<0>(lo0), x0, 0); vj_mac_at_v7<4>(sub, vj_i8<1>(lo0), x0, 4); vj_mac_at_v7<4>(sub, vj_i8<2>(lo0), x0, 8); vj_mac_at_v7<4>(sub, vj_i8<3>(lo0), x0, 12);
                vj_mac_at_v7<4>(sub, vj_i8<0>(lo1), x1, 0); vj_mac_at_v7<4>(sub, vj_i8<1>(lo1), x1, 4); vj_mac_at_v7<4>(sub, vj_i8<2>(lo1), x1, 8); vj_mac_at_v7<4>(sub, vj_i8<3>(lo1), x1, 12);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const VjExpF16 x0 = xp[4 + 2 * h + 0], x1 = xp[4 + 2 * h + 1];
#ifndef VJ_EMU
                __builtin_amdgcn_sched_barrier(0);
#endif
                const uint32_t hi0 = vj_iq4_nib4_v7(q[4 * I + 2 * h + 0], 4u);
                const uint32_t hi1 = vj_iq4_nib4_v7(q[4 * I + 2 * h + 1], 4u);
                vj_mac_at_v7<4>(sub, vj_i8<0>(hi0), x0, 0); vj_mac_at_v7<4>(sub, vj_i8<1>(hi0), x0, 4); vj_mac_at_v7<4>(sub, vj_i8<2>(hi0), x0, 8); vj_mac_at_v7<4>(sub, vj_i8<3>(hi0), x0, 12);
                vj_mac_at_v7<4>(sub, vj_i8<0>(hi1), x1, 0); vj_mac_at_v7<4>(sub, vj_i8<1>(hi1), x1, 4); vj_mac_at_v7<4>(sub, vj_i8<2>(hi1), x1, 8); vj_mac_at_v7<4>(sub, vj_i8<3>(hi1), x1, 12);
            }
        } else if constexpr (T == 2) {
            const VjExpF16 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
#ifndef VJ_EMU
            __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t raw = q[4 * I + j];
                const uint32_t lo = vj_iq4_nib4_v7(raw, 0u), hi = vj_iq4_nib4_v7(raw, 4u);
                const VjExpF16& xl = (j < 2) ? x0 : x1;
                const VjExpF16& xh = (j < 2) ? x2 : x3;
                const int b = (j & 1) * 8;
                vj_mac_at_v7<2>(sub, vj_i8<0>(lo), xl, b + 0); vj_mac_at_v7<2>(sub, vj_i8<1>(lo), xl, b + 2);
                vj_mac_at_v7<2>(sub, vj_i8<2>(lo), xl, b + 4); vj_mac_at_v7<2>(sub, vj_i8<3>(lo), xl, b + 6);
                vj_mac_at_v7<2>(sub, vj_i8<0>(hi), xh, b + 0); vj_mac_at_v7<2>(sub, vj_i8<1>(hi), xh, b + 2);
                vj_mac_at_v7<2>(sub, vj_i8<2>(hi), xh, b + 4); vj_mac_at_v7<2>(sub, vj_i8<3>(hi), xh, b + 6);
            }
        } else {
            const VjExpF16 x0 = xp[0], x1 = xp[1];
#ifndef VJ_EMU
            __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t raw = q[4 * I + j];
                const uint32_t lo = vj_iq4_nib4_v7(raw, 0u), hi = vj_iq4_nib4_v7(raw, 4u);
                vj_mac_at_v7<1>(sub, vj_i8<0>(lo), x0, 4 * j + 0); vj_mac_at_v7<1>(sub, vj_i8<1>(lo), x0, 4 * j + 1);
                vj_mac_at_v7<1>(sub, vj_i8<2>(lo), x0, 4 * j + 2); vj_mac_at_v7<1>(sub, vj_i8<3>(lo), x0, 4 * j + 3);
                vj_mac_at_v7<1>(sub, vj_i8<0>(hi), x1, 4 * j + 0); vj_mac_at_v7<1>(sub, vj_i8<1>(hi), x1, 4 * j + 1);
                vj_mac_at_v7<1>(sub, vj_i8<2>(hi), x1, 4 * j + 2); vj_mac_at_v7<1>(sub, vj_i8<3>(hi), x1, 4 * j + 3);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] += db * sub[t];
    }
}
template <int T, int BLOCKS> VJ_FI void vj_iq4_row_v7(uint64_t w, float* acc, uint64_t x) {
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma nounroll
    for (int b = 0; b < BLOCKS; ++b) {
        const uint64_t bp = w + (uint64_t)b * 136u;
        const uint64_t base = x + (uint64_t)b * 256u * T * 4u;
        const VjU2 hd = vj_ld<VjU2>(bp);
        uint32_t q[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) { const VjU4 v = vj_ld<VjU4>(bp + 8u + 16u * i); q[4 * i] = v.x; q[4 * i + 1] = v.y; q[4 * i + 2] = v.z; q[4 * i + 3] = v.w; }
        vj_iq4_half_v7<T>(hd.x, hd.y, q, base, acc);
#pragma unroll
        for (int i = 0; i < 4; ++i) { const VjU4 v = vj_ld<VjU4>(bp + 72u + 16u * i); q[4 * i] = v.x; q[4 * i + 1] = v.y; q[4 * i + 2] = v.z; q[4 * i + 3] = v.w; }
        vj_iq4_half_v7<T>((hd.x & 0xffffu) | ((hd.x >> 8) & 0x00ff0000u), hd.y >> 16, q, base + 128u * T * 4u, acc);
    }
}
// Tiles of 16 tokens = two neighbour tiles of 8 of one expert (plan v3 puts such pairs first: tasks 2p and 2p + 1; count word 4 = number of pairs).
// Layouts of x, a and d stay those of 8 tokens. REST: the tiles of 8 behind the pairs; returns the first one and makes n_tasks their number.
template <bool REST> VJ_FI uint32_t vj_pair_rest(VjHy41ExpertArgs& a) {
    if constexpr (!REST) return 0u;
#ifdef VJ_EMU
    const uint32_t f = 2u * vj_ld<uint32_t>(a.count + 16u);
#else
    const uint32_t f = 2u * *(const __attribute__((address_space(4))) uint32_t*)(a.count + 16u);
#endif
    a.n_tasks -= f; return f;
}
template <int T, bool REST = false> VJ_FI void vj_up_iq4_v7_body(VjHy41ExpertArgs a) {
#ifdef VJ_EMU
    if (a.count) a.n_tasks = vj_ld<uint32_t>(a.count);
#else
    if (a.count) a.n_tasks = *(const __attribute__((address_space(4))) uint32_t*)a.count;
#endif
    const uint32_t first = vj_pair_rest<REST>(a);
    const uint32_t wgs_per_task = a.up ? 4u : 2u;
    const uint32_t tot_wgs = a.n_tasks * wgs_per_task;
    const uint32_t stride = a.pad;
    for (uint32_t wg = blockIdx.x; wg < tot_wgs; wg += stride) {
        const uint32_t task = first + wg / wgs_per_task, loc = wg % wgs_per_task;
        const uint32_t up = a.up ? (loc >> 1) : 0u, row = (loc & 1u) * 256u + threadIdx.x;
        const uint32_t e = ((const __attribute__((address_space(4))) uint32_t*)a.tasks)[task];
        float acc[T];
        vj_iq4_row_v7<T, 6>((up ? a.up + (uint64_t)e * a.up_stride : a.gate + (uint64_t)e * a.gate_stride) + (uint64_t)row * (6u * 136u), acc, a.x + (uint64_t)task * 1536u * T * 4u);
        vj_store<T>((up ? a.y2 : a.y) + ((uint64_t)task * 512u + row) * T * 4u, acc);
    }
}
template <int T, bool REST = false> VJ_FI void vj_dn_iq4_v7_body(VjHy41ExpertArgs a) {
#ifdef VJ_EMU
    if (a.count) a.n_tasks = vj_ld<uint32_t>(a.count);
#else
    if (a.count) a.n_tasks = *(const __attribute__((address_space(4))) uint32_t*)a.count;
#endif
    const uint32_t first = vj_pair_rest<REST>(a);
    const uint32_t tot_wgs = a.n_tasks * 6u;
    const uint32_t stride = a.pad;
    for (uint32_t wg = blockIdx.x; wg < tot_wgs; wg += stride) {
        const uint32_t task = first + wg / 6u, row = (wg % 6u) * 256u + threadIdx.x;
        const uint32_t e = ((const __attribute__((address_space(4))) uint32_t*)a.tasks)[task];
        float acc[T];
        vj_iq4_row_v7<T, 2>(a.gate + (uint64_t)e * a.gate_stride + (uint64_t)row * (2u * 136u), acc, a.x + (uint64_t)task * 512u * T * 4u);
#pragma unroll
        for (int t = 0; t < T; ++t) vj_st<float>(a.y + (((uint64_t)task * T + t) * 1536u + row) * 4u, acc[t]);
    }
}
// Persistent strided 256-th WGs for the other 4 formats (T={8,4,2,1}) — zero wasted empty WGs + 100% compatible with v7 4-class plan!
template <int F, int T, bool REST = false> VJ_FI void vj_up_persist_v7(VjHy41ExpertArgs a) {
    __shared__ __align__(16) uint32_t lut[(VjIq<F>::kWords + 3) & ~3];
#ifdef VJ_EMU
    if (a.count) a.n_tasks = vj_ld<uint32_t>(a.count);
#else
    if (a.count) a.n_tasks = *(const __attribute__((address_space(4))) uint32_t*)a.count;
#endif
    const uint32_t first = vj_pair_rest<REST>(a);
    const uint32_t wgs_per_task = a.up ? 4u : 2u;
    const uint32_t tot_wgs = a.n_tasks * wgs_per_task;
    if (blockIdx.x >= tot_wgs) return;
    vj_lut<F>(lut, a.table);
    const uint32_t stride = a.pad;
    for (uint32_t wg = blockIdx.x; wg < tot_wgs; wg += stride) {
        const uint32_t task = first + wg / wgs_per_task, loc = wg % wgs_per_task;
        const uint32_t up = a.up ? (loc >> 1) : 0u, row = (loc & 1u) * 256u + threadIdx.x;
        const uint32_t e = ((const __attribute__((address_space(4))) uint32_t*)a.tasks)[task];
        float acc[T];
        vj_row<F, T, 6>((up ? a.up + (uint64_t)e * a.up_stride : a.gate + (uint64_t)e * a.gate_stride) + (uint64_t)row * (6 * VjIq<F>::kBytes), acc, a.x + (uint64_t)task * 1536u * T * 4u, lut);
        vj_store<T>((up ? a.y2 : a.y) + ((uint64_t)task * 512u + row) * T * 4u, acc);
    }
}
template <int F, int T, bool REST = false> VJ_FI void vj_dn_persist_v7(VjHy41ExpertArgs a) {
    __shared__ __align__(16) uint32_t lut[(VjIq<F>::kWords + 3) & ~3];
#ifdef VJ_EMU
    if (a.count) a.n_tasks = vj_ld<uint32_t>(a.count);
#else
    if (a.count) a.n_tasks = *(const __attribute__((address_space(4))) uint32_t*)a.count;
#endif
    const uint32_t first = vj_pair_rest<REST>(a);
    const uint32_t tot_wgs = a.n_tasks * 6u;
    if (blockIdx.x >= tot_wgs) return;
    vj_lut<F>(lut, a.table);
    const uint32_t stride = a.pad;
    for (uint32_t wg = blockIdx.x; wg < tot_wgs; wg += stride) {
        const uint32_t task = first + wg / 6u, row = (wg % 6u) * 256u + threadIdx.x;
        const uint32_t e = ((const __attribute__((address_space(4))) uint32_t*)a.tasks)[task];
        float acc[T];
        vj_row<F, T, 2>(a.gate + (uint64_t)e * a.gate_stride + (uint64_t)row * (2 * VjIq<F>::kBytes), acc, a.x + (uint64_t)task * 512u * T * 4u, lut);
#pragma unroll
        for (int t = 0; t < T; ++t) vj_st<float>(a.y + (((uint64_t)task * T + t) * 1536u + row) * 4u, acc[t]);
    }
}

// ================ tiles of 16 tokens (v8): x of tokens 0..7 at x, of 8..15 one task further (xs bytes). Every sum runs in the order of two tiles
// of 8, so the bits are the same; a weight is unpacked once instead of twice.
VJ_FI void vj_iq4_half_t16(uint32_t r0, uint32_t r1, const uint32_t* q, uint64_t x, uint64_t xs, float* acc) {
    const float d = vj_h2f(r0);
#pragma unroll
    for (int I = 0; I < 4; ++I) {
        const uint32_t s = ((r1 >> (4 * I)) & 15u) | (((r0 >> (16 + 2 * I)) & 3u) << 4);
        const float db = d * (float)((int)s - 32);
        const VjExpF16Ptr xa = (VjExpF16Ptr)(x + (uint64_t)I * 32u * 8u * 4u), xb = (VjExpF16Ptr)(x + xs + (uint64_t)I * 32u * 8u * 4u);
        float sub[16];
#pragma unroll
        for (int t = 0; t < 16; ++t) sub[t] = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t c = vj_iq4_nib4_v7(q[4 * I + (j & 3)], j < 4 ? 0u : 4u);
            {
                const VjExpF16 a0 = xa[2 * j], b0 = xb[2 * j];
#ifndef VJ_EMU
                __builtin_amdgcn_sched_barrier(0);
#endif
                vj_mac_at_v7<8>(sub, vj_i8<0>(c), a0, 0); vj_mac_at_v7<8>(sub + 8, vj_i8<0>(c), b0, 0);
                vj_mac_at_v7<8>(sub, vj_i8<1>(c), a0, 8); vj_mac_at_v7<8>(sub + 8, vj_i8<1>(c), b0, 8);
            }
            {
                const VjExpF16 a1 = xa[2 * j + 1], b1 = xb[2 * j + 1];
#ifndef VJ_EMU
                __builtin_amdgcn_sched_barrier(0);
#endif
                vj_mac_at_v7<8>(sub, vj_i8<2>(c), a1, 0); vj_mac_at_v7<8>(sub + 8, vj_i8<2>(c), b1, 0);
                vj_mac_at_v7<8>(sub, vj_i8<3>(c), a1, 8); vj_mac_at_v7<8>(sub + 8, vj_i8<3>(c), b1, 8);
            }
        }
#pragma unroll
        for (int t = 0; t < 16; ++t) acc[t] += db * sub[t];
    }
}
// half a block of the other formats at a time (parts 0..3 of the struct), to stay below 64 registers
template <int F> VJ_FI void vj_head_half16(VjIq<F>& q, uint64_t p, int half) {
    if constexpr (F == kF_IQ3S) q.head_half(p, half);
    else if constexpr (F == kF_IQ3XXS) {
        if (half == 0) q.d = vj_ld<uint16_t>(p);
        vj_words<8>(p + 2u + 32u * half, q.r); vj_words<4>(p + 66u + 16u * half, q.r + 16);
    } else if constexpr (F == kF_IQ2S) {
        if (half == 0) q.d = vj_ld<uint16_t>(p);
        vj_words<4>(p + 2u + 16u * half, q.r); vj_words<4>(p + 34u + 16u * half, q.r + 8); q.r[16] = vj_ld<uint32_t>(p + 66u + 4u * half); q.r[18] = vj_ld<uint32_t>(p + 74u + 4u * half);
    } else if constexpr (F == kF_IQ2XXS) {
        if (half == 0) q.d = vj_ld<uint16_t>(p);
        vj_words<8>(p + 2u + 32u * half, q.r);
    } else static_assert(F == kF_IQ3S, "format");
}
template <int F> VJ_FI void vj_fold16(float d, float* tot, float* sub) {
#pragma unroll
    for (int t = 0; t < 16; ++t) { tot[t] += d * sub[t]; sub[t] = 0.f; }
}
template <int F, int I, int Q> VJ_FI void vj_quads16(const VjIq<F>& b, float* sub, uint64_t x, uint64_t xs, const uint32_t* lut, float* tot) {
    if constexpr (Q < 8) {
#ifndef VJ_EMU
        if constexpr (F == kF_IQ2S) __builtin_amdgcn_sched_barrier(0);         // no codes unpacked ahead: 64 registers
#endif
        const uint32_t c = b.template quad<I, Q>(lut);
        const VjExpF16Ptr xa = (VjExpF16Ptr)(x + (uint64_t)Q * 128u), xb = (VjExpF16Ptr)(x + xs + (uint64_t)Q * 128u);
        {
            const VjExpF16 a0 = xa[0], b0 = xb[0];
#ifndef VJ_EMU
            __builtin_amdgcn_sched_barrier(0);
#endif
            vj_mac_at_v7<8>(sub, vj_i8<0>(c), a0, 0); vj_mac_at_v7<8>(sub + 8, vj_i8<0>(c), b0, 0);
            vj_mac_at_v7<8>(sub, vj_i8<1>(c), a0, 8); vj_mac_at_v7<8>(sub + 8, vj_i8<1>(c), b0, 8);
        }
        {
            const VjExpF16 a1 = xa[1], b1 = xb[1];
#ifndef VJ_EMU
            __builtin_amdgcn_sched_barrier(0);
#endif
            vj_mac_at_v7<8>(sub, vj_i8<2>(c), a1, 0); vj_mac_at_v7<8>(sub + 8, vj_i8<2>(c), b1, 0);
            vj_mac_at_v7<8>(sub, vj_i8<3>(c), a1, 8); vj_mac_at_v7<8>(sub + 8, vj_i8<3>(c), b1, 8);
        }
        if constexpr (F == kF_IQ2S && Q == 3) vj_fold16<F>(b.db, tot, sub);
        if constexpr (Q == 7) {
            float d = b.db;
            if constexpr (F == kF_IQ2S) d = vj_h2f(b.d) * (0.5f + (float)(vj_byte<72 + I>(b.r) >> 4)) * 0.25f;      // made here: one register less than db2 of part()
            vj_fold16<F>(d, tot, sub);
        }
        vj_quads16<F, I, Q + 1>(b, sub, x, xs, lut, tot);
    }
}
template <int F, int I> VJ_FI void vj_parts16(VjIq<F>& b, float* sub, uint64_t x, uint64_t xs, const uint32_t* lut, float* tot) {
    if constexpr (I < 4) { b.template part<I>(); vj_quads16<F, I, 0>(b, sub, x + (uint64_t)I * 1024u, xs, lut, tot); vj_parts16<F, I + 1>(b, sub, x, xs, lut, tot); }
}
template <int F, int BLOCKS> VJ_FI void vj_row16(uint64_t w, float* acc, uint64_t x, uint64_t xs, const uint32_t* lut) {
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.f;
#pragma nounroll
    for (int b = 0; b < BLOCKS; ++b) {
        const uint64_t bp = w + (uint64_t)b * VjIq<F>::kBytes, base = x + (uint64_t)b * 8192u;
        if constexpr (F == kF_IQ4XS) {
            VjU2 hd = vj_ld<VjU2>(bp);
#pragma nounroll
            for (int half = 0; half < 2; ++half) {
                uint32_t q[16];
#pragma unroll
                for (int i = 0; i < 4; ++i) { const VjU4 v = vj_ld<VjU4>(bp + 8u + 64u * half + 16u * i); q[4 * i] = v.x; q[4 * i + 1] = v.y; q[4 * i + 2] = v.z; q[4 * i + 3] = v.w; }
                vj_iq4_half_t16(hd.x, hd.y, q, base + 4096u * half, xs, acc);
                hd.x = (hd.x & 0xffffu) | ((hd.x >> 8) & 0x00ff0000u); hd.y >>= 16;
            }
        } else {
            VjIq<F> q; float sub[16];
#pragma unroll
            for (int t = 0; t < 16; ++t) sub[t] = 0.f;
#pragma nounroll
            for (int half = 0; half < 2; ++half) { vj_head_half16<F>(q, bp, half); vj_parts16<F, 0>(q, sub, base + 4096u * half, xs, lut, acc); }
        }
    }
}
template <int F> VJ_FI void vj_pair_count(VjHy41ExpertArgs& a) {
#ifdef VJ_EMU
    a.n_tasks = vj_ld<uint32_t>(a.count);
#else
    a.n_tasks = *(const __attribute__((address_space(4))) uint32_t*)a.count;
#endif
}
// n_tasks and count: pairs. Weights are found with the expert of the first tile
template <int F> VJ_FI void vj_up_t16(VjHy41ExpertArgs a) {
    __shared__ __align__(16) uint32_t lut[F == kF_IQ4XS ? 4 : (VjIq<F>::kWords + 3) & ~3];
    vj_pair_count<F>(a);
    const uint32_t per = a.up ? 4u : 2u, tot = a.n_tasks * per, stride = a.pad;
    if (blockIdx.x >= tot) return;
    if constexpr (F != kF_IQ4XS) vj_lut<F>(lut, a.table);
    for (uint32_t wg = blockIdx.x; wg < tot; wg += stride) {
        const uint32_t task = wg / per * 2u, loc = wg % per, up = a.up ? (loc >> 1) : 0u, row = (loc & 1u) * 256u + threadIdx.x;
        const uint32_t e = ((const __attribute__((address_space(4))) uint32_t*)a.tasks)[task];
        float acc[16];
        vj_row16<F, 6>((up ? a.up + (uint64_t)e * a.up_stride : a.gate + (uint64_t)e * a.gate_stride) + (uint64_t)row * (6 * VjIq<F>::kBytes), acc, a.x + (uint64_t)task * (1536u * 8u * 4u), 1536u * 8u * 4u, lut);
        const uint64_t y = (up ? a.y2 : a.y) + ((uint64_t)task * 512u + row) * 32u;
        vj_store<8>(y, acc); vj_store<8>(y + 512u * 32u, acc + 8);
    }
}
template <int F> VJ_FI void vj_dn_t16(VjHy41ExpertArgs a) {
    __shared__ __align__(16) uint32_t lut[F == kF_IQ4XS ? 4 : (VjIq<F>::kWords + 3) & ~3];
    vj_pair_count<F>(a);
    const uint32_t tot = a.n_tasks * 6u, stride = a.pad;
    if (blockIdx.x >= tot) return;
    if constexpr (F != kF_IQ4XS) vj_lut<F>(lut, a.table);
    for (uint32_t wg = blockIdx.x; wg < tot; wg += stride) {
        const uint32_t task = wg / 6u * 2u, row = (wg % 6u) * 256u + threadIdx.x;
        const uint32_t e = ((const __attribute__((address_space(4))) uint32_t*)a.tasks)[task];
        float acc[16];
        vj_row16<F, 2>(a.gate + (uint64_t)e * a.gate_stride + (uint64_t)row * (2 * VjIq<F>::kBytes), acc, a.x + (uint64_t)task * (512u * 8u * 4u), 512u * 8u * 4u, lut);
#pragma unroll
        for (int t = 0; t < 16; ++t) vj_st<float>(a.y + (((uint64_t)task * 8u + t) * 1536u + row) * 4u, acc[t]);
    }
}
#if !defined(VJ_EMU) && !defined(VJ_EXPERT_LIB)
#define VJ_UP_IQ4V7(T) extern "C" __global__ VJ_WG256 void vj_hy41_pre_up_iq4xs_v7_t##T(VjHy41ExpertArgs a) { vj_up_iq4_v7_body<T>(a); }
#define VJ_DN_IQ4V7(T) extern "C" __global__ VJ_WG256 void vj_hy41_pre_down_iq4xs_v7_t##T(VjHy41ExpertArgs a) { vj_dn_iq4_v7_body<T>(a); }
VJ_UP_IQ4V7(8) VJ_UP_IQ4V7(4) VJ_UP_IQ4V7(2) VJ_UP_IQ4V7(1)
VJ_DN_IQ4V7(8) VJ_DN_IQ4V7(4) VJ_DN_IQ4V7(2) VJ_DN_IQ4V7(1)
#define VJ_UP_PV7(N, F, T) extern "C" __global__ VJ_WG256 void vj_hy41_pre_up_##N##_v7_t##T(VjHy41ExpertArgs a) { vj_up_persist_v7<F, T>(a); }
#define VJ_DN_PV7(N, F, T) extern "C" __global__ VJ_WG256 void vj_hy41_pre_down_##N##_v7_t##T(VjHy41ExpertArgs a) { vj_dn_persist_v7<F, T>(a); }
#define VJ_T4(M, N, F) M(N, F, 8) M(N, F, 4) M(N, F, 2) M(N, F, 1)
VJ_T4(VJ_UP_PV7, iq3s, kF_IQ3S) VJ_T4(VJ_UP_PV7, iq3xxs, kF_IQ3XXS) VJ_T4(VJ_UP_PV7, iq2s, kF_IQ2S) VJ_T4(VJ_UP_PV7, iq2xxs, kF_IQ2XXS)
VJ_T4(VJ_DN_PV7, iq3s, kF_IQ3S) VJ_T4(VJ_DN_PV7, iq3xxs, kF_IQ3XXS)
#endif
