// SPDX-License-Identifier: AGPL-3.0-only
// Weighted latents of the attention core without scalar loads of the probabilities, in the ORDER of vj_hy41_pre_values_v2, so the same bits (vj_hy41_prefill_vals has another order).
// One wave = 64 latent columns, 32 tokens. Lane 16 g + k: token k (and 16 + k), latent column 16 g + (k + i) mod 16 for accumulator i; the value of the wanted column comes from its lane inside
// the product (DPP row rotation).
//   block of 64 positions: s = fma(value, probability, s) from 0 upwards; piece of `chunk` positions (today's cut: 64 x values_chunk_w): t = s f for the first block, t = fma(s, f, t) for the others; pieces added upwards
//   partials [group][head][64 columns][piece][token][lane], 8192 bytes per wave, t lives there between two blocks; count: one word per (group, head, 64 columns), zero before the first use and left at zero
//   grid: groups in a line: head x 8 blocks of 64 columns (fastest), then group of 32 tokens x piece
#include "vj_hy41_prefill_common.hiph"
#ifndef VJ_FI
#define VJ_FI __device__ __forceinline__
#endif
struct VjHy41ValsArgs { uint64_t cache, e, f, lat, scratch, count; uint32_t pos, nh, W, sparse, chunk, chunks; };      // chunk: positions of a piece, a multiple of 64
#ifndef VJ_EMU      // sixteen lanes at once: the emulator has a reference with the same order of sums (tests/test_hy41_prefill_flow.cpp, run_vals_emu)
#define UNR _Pragma("unroll")
#define BAR() __builtin_amdgcn_sched_barrier(0)
namespace vj_vals {
template <int N> VJ_FI void mac(float& a, float w, float x) {
    if constexpr (N == 0) __asm__("v_fmac_f32_e32 %0, %1, %2" : "+v"(a) : "v"(w), "v"(x));
    else __asm__("v_fmac_f32_dpp %0, %1, %2 row_ror:%c3 row_mask:0xf bank_mask:0xf" : "+v"(a) : "v"(w), "v"(x), "n"(16 - N));
}
template <class T> VJ_FI T ldv(uint64_t base, uint32_t v, uint32_t imm = 0) { typedef T __attribute__((aligned(4))) U; return *reinterpret_cast<const __attribute__((address_space(1))) U*>(base + v + imm); }
VJ_FI uint32_t own(uint32_t) { uint32_t v; __asm__ volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\tv_mbcnt_hi_u32_b32 %0, -1, %0" : "=&v"(v)); return v; }     // the lane, made again where it is used
template <int I = 0> VJ_FI void diag(float* acc, float w, float x) { if constexpr (I < 16) { mac<I>(acc[I], w, x); diag<I + 1>(acc, w, x); } }
constexpr int LAG = 4;     // columns between the request and the use of x
constexpr int E = 4;       // tokens put into the sum of the piece at a time: 8 do not fit into 84 registers
constexpr int kE = 4;      // columns of x asked for at once, 16 - LAG held
template <int SP> VJ_FI void ask_c(uint32_t* v, uint64_t cache, uint32_t pos, uint32_t d64) {     // the values of four positions, two halves in a word
    if constexpr (SP) { const VjU2 q = ldv<VjU2>(cache + ((uint64_t)(pos >> 2) * 576u + d64) * 8u, own(0) * 8u); v[0] = q[0]; v[1] = q[1]; }
    else { const uint64_t r = cache + ((uint64_t)(pos & 1023u) * 576u + d64) * 2u; const uint32_t l = own(0) * 2u; typedef const __attribute__((address_space(1))) uint16_t* P;
        const uint32_t a = *(P)(r + l), b = *(P)(r + 2304u + l); v[0] = a | (uint32_t)*(P)(r + 1152u + l) << 16; v[1] = b | (uint32_t)*(P)(r + 3456u + l) << 16; }
}
// half HI of a word as FP32, by the instruction that reads it in vj_hy41_pre_values_v2: half * 1 + (-0), exact
template <int HI> VJ_FI float half_of(uint32_t q) { float r; if constexpr (HI) __asm__("v_fma_mix_f32 %0, %1, 1.0, %2 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "=v"(r) : "v"(q), "s"(-0.f)); else __asm__("v_fma_mix_f32 %0, %1, 1.0, %2 op_sel_hi:[1,0,0]" : "=v"(r) : "v"(q), "s"(-0.f)); return r; }
template <int C, class F> VJ_FI void positions(float* acc, float* xa, float* xb, uint32_t* q, const F& ask) {
    if constexpr (C < 16) {
        BAR(); const float w = half_of<C & 1>(q[(C >> 1) & 3]), x0 = xa[C], x1 = xb[C]; BAR();
        mac<0>(acc[0], w, x0); mac<0>(acc[16], w, x1); BAR(); diag<1>(acc, w, x0); diag<1>(acc + 16, w, x1); BAR(); ask(C); BAR(); positions<C + 1>(acc, xa, xb, q, ask);
    }
}
template <int SP> VJ_FI void vals(const VjHy41ValsArgs& a) {
    const uint32_t G = blockIdx.y / a.chunks, part = blockIdx.y - G * a.chunks, h = blockIdx.x >> 3, d64 = (blockIdx.x & 7u) * 64u, p0 = a.pos + G * 32u, first = SP || p0 < 512u ? 0u : p0 - 512u;
    const uint64_t g = (uint64_t)G * a.nh + h, e = a.e + g * a.W * 64u * 128u, fb = a.f + g * a.W * 128u;
    const uint32_t c0 = part * a.chunk, end = p0 + 32u - first, c1 = c0 + a.chunk < end ? c0 + a.chunk : end;
    float acc[32], xs[2][16], f[2], fn[2]; uint32_t q[4];
    const uint32_t tl = (uint32_t)g * 8u + (blockIdx.x & 7u); const uint64_t tile = a.scratch + (uint64_t)tl * a.chunks * 8192u, o = tile + part * 8192u; typedef __attribute__((address_space(1))) float* Out;
UNR for (int t = 0; t < 32; ++t) acc[t] = 0.f;
    if (c0 < c1) {
        { const uint32_t v = (own(0) & 15u) * 4u;
UNR     for (int c = 0; c < 16 - LAG; ++c) xs[0][c] = ldv<float>(e + c0 * 128ull, v, c * 128), xs[1][c] = ldv<float>(e + c0 * 128ull, v, c * 128 + 64);
        fn[0] = ldv<float>(fb + (c0 >> 6) * 128ull, v), fn[1] = ldv<float>(fb + (c0 >> 6) * 128ull, v, 64); }
        ask_c<SP>(q, a.cache, first + c0, d64); ask_c<SP>(q + 2, a.cache, first + c0 + 4u, d64);
#pragma nounroll
        for (uint32_t c = c0; c < c1; c += 16u) {
            if (!(c & 63u)) { f[0] = fn[0], f[1] = fn[1]; const uint32_t n = c + 64u < c1 ? (c >> 6) + 1u : c >> 6, v = (own(0) & 15u) * 4u; fn[0] = ldv<float>(fb + n * 128ull, v), fn[1] = ldv<float>(fb + n * 128ull, v, 64); }
            positions<0>(acc, xs[0], xs[1], q, [&](int C) __attribute__((always_inline)) {
                if (C % kE == kE - 1) { const uint32_t v = (own(0) & 15u) * 4u, z = c + C + 17u - kE - LAG, n = z < c1 ? z : c0; const uint64_t xn = e + n * 128ull;
UNR                 for (int i = 0; i < kE; ++i) xs[0][(C + 17 - kE - LAG + i) & 15] = ldv<float>(xn, v, i * 128), xs[1][(C + 17 - kE - LAG + i) & 15] = ldv<float>(xn, v, i * 128 + 64); }
                if (C % 4 == 3) { const uint32_t z = c + C + 5u, n = z < c1 ? z : c0; ask_c<SP>(q + ((C >> 1) & 2), a.cache, first + n, d64); }
            });
            if ((c & 63u) == 48u || c + 16u >= c1) {                       // end of a block: into the sum of the piece, E tokens at a time
                const bool one = (c & ~63u) == c0; const uint64_t p = o; const uint32_t v = own(0) * 4u;
UNR             for (int h = 0; h < 32; h += E) { float z[E]; BAR(); const float fh = f[h >> 4];
                    if (one) {
UNR                     for (int t = 0; t < E; ++t) z[t] = acc[h + t] * fh;
                    } else {
UNR                     for (int t = 0; t < E; ++t) z[t] = ldv<float>(p, v, (h + t) * 256);
                        BAR();
UNR                     for (int t = 0; t < E; ++t) z[t] = __builtin_fmaf(acc[h + t], fh, z[t]);
                    }
                    BAR();
UNR                 for (int t = 0; t < E; ++t) *reinterpret_cast<Out>(p + (h + t) * 256 + v) = z[t], acc[h + t] = 0.f;
                    BAR(); }
            }
        }
    }
    const uint32_t lane = own(0), vl = lane * 4u; const uint64_t y = a.lat + (g * 512u + d64) * 128u;
    const auto store = [&](const float* v, uint32_t hh) __attribute__((always_inline)) { const uint32_t k = lane & 15u;
UNR     for (int t = 0; t < 16; ++t) vj_st<float>(y + (((lane & 48u) + ((k + t) & 15u)) * 32u + hh + k) * 4u, v[t]); };
    if (c0 >= c1) {
UNR     for (int t = 0; t < 32; ++t) *reinterpret_cast<Out>(o + t * 256 + vl) = 0.f;
    }
    uint32_t n = 0; const auto cnt = (__attribute__((address_space(1))) uint32_t*)a.count + tl;
    __syncthreads(); if (own(0) == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n); if (n != a.chunks) return;
#pragma nounroll
    for (uint32_t hh = 0; hh < 32u; hh += 16u) { float v[16], nx[16];
UNR     for (int t = 0; t < 16; ++t) v[t] = -0.f, nx[t] = ldv<float>(tile + hh * 256, vl, t * 256);
#pragma nounroll
        for (uint32_t k = 1; k <= a.chunks; ++k) { const uint32_t kn = k < a.chunks ? k : 0u;
UNR         for (int t = 0; t < 16; ++t) { v[t] += nx[t]; nx[t] = ldv<float>(tile + kn * 8192ull + hh * 256, vl, t * 256); } }
        store(v, hh); }
    if (own(0) == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
}  // namespace vj_vals
#define VJ_VALS_WAVE __attribute__((amdgpu_flat_work_group_size(64, 64), amdgpu_num_vgpr(84)))
extern "C" __global__ VJ_VALS_WAVE void vj_hy41_pre_same_vals_sparse(VjHy41ValsArgs a) { vj_vals::vals<1>(a); }
extern "C" __global__ VJ_VALS_WAVE void vj_hy41_pre_same_vals_window(VjHy41ValsArgs a) { vj_vals::vals<0>(a); }
#undef UNR
#undef BAR
#endif
