// SPDX-License-Identifier: AGPL-3.0-only
// Dense products of the batched prefill without scalar loads of x: up to four matrices with the same x in one launch. A module of its own, so the source of vj_hy41_prefill_gemm stays what the limits of the layer check were computed with.
// One wave = 64 rows, 32 tokens. Lane 16 g + k: token k (and 16 + k), row 16 g + (k + i) mod 16 for accumulator i. One load of x is one cache line, 16 tokens of a column; the weight of
// the wanted row comes from its lane inside the product itself (DPP row rotation). A column that is used up is replaced at once by the one 16 further on.
// A row's columns are added in the same order as in vj_gemm_part_kind_bx, pieces in the same order as in vj_gemm_join_bx: with the same piece length the same bits.
//   partials [group][64 rows][piece][token][lane], 8192 bytes per wave; count as there: one word per (matrix, group, 64 rows), zero before the first use and left at zero
//   grid: groups in a line: matrix, group of 32 tokens, piece, 64 rows (fastest). chunk is a multiple of 64
// MEASURED, card 0, 128 rows, us, before -> after (split-prefill-diag, diag1): out 594 -> 484, shared_down 140 -> 112, qa+gate|kv_a 896 -> 606, router|rd+shared 579 -> 416
#ifndef VJ_HY41_GEMM_BODIES
#define VJ_HY41_GEMM_BODIES
#endif
#include "vj_hy41_prefill_gemm.hip"
#ifndef VJ_FI
#define VJ_FI __device__ __forceinline__
#endif
struct VjHy41DiagArgs { uint64_t x, scratch, count, w[4], y[4]; uint32_t rows[4], y_rows[4], flags[4], chunk[4], stride[4], kind[4]; uint32_t cols, x_cols, groups, mats, n_out, pad; };      // kind 1 Q8, 0 FP32
#ifndef VJ_EMU
#define VJ_DIAG_UNR _Pragma("unroll")
#define VJ_DIAG_BAR() __builtin_amdgcn_sched_barrier(0)
namespace vj_diag {
constexpr int kAhead = 8;                                                  // columns of x asked for at once
struct VjDiagArgs { uint64_t w, x, y, scratch, count; uint32_t cols, rows, groups, stride, chunk, chunks, flags, mats, x_cols, y_rows; };
template <int N> VJ_FI void mac(float& a, float w, float x) {
    if constexpr (N == 0) __asm__("v_fmac_f32_e32 %0, %1, %2" : "+v"(a) : "v"(w), "v"(x));
    else __asm__("v_fmac_f32_dpp %0, %1, %2 row_ror:%c3 row_mask:0xf bank_mask:0xf" : "+v"(a) : "v"(w), "v"(x), "n"(16 - N));
}
template <class T> VJ_FI T ldv(uint64_t base, uint32_t v, uint32_t imm = 0) { typedef T __attribute__((aligned(4))) U; return *reinterpret_cast<const __attribute__((address_space(1))) U*>(base + v + imm); }
VJ_FI uint32_t own(uint32_t) { uint32_t v; __asm__ volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\tv_mbcnt_hi_u32_b32 %0, -1, %0" : "=&v"(v)); return v; }     // the lane, made again where it is used
template <int I = 0> VJ_FI void diag(float* acc, float w, float x) { if constexpr (I < 16) { mac<I>(acc[I], w, x); diag<I + 1>(acc, w, x); } }
// Weights of 32 columns (Q8: half a line of the row) or 16 (FP32: a line). Scales: two in a word, a line is asked for once in 64 columns.
template <int KIND> constexpr uint32_t kCols = KIND == 1 ? 32u : 16u; template <int KIND> constexpr int kQ = KIND == 1 ? 2 : 4;
template <int KIND> VJ_FI void ask_w(VjU4* q, uint64_t w, uint32_t c, uint32_t stride, int from = 0, int n = kQ<KIND>) { const uint32_t v = own(0) * (stride & 0xffffffu);
VJ_DIAG_UNR for (int i = 0; i < n; ++i) q[from + i] = ldv<VjU4>(w + c * (KIND == 1 ? 1 : 4), v, 16 * (from + i)); }
VJ_FI uint32_t ask_s(uint64_t sc, uint32_t c, uint32_t stride) { return ldv<uint32_t>(sc + c / 16, own(0) * (stride & 0xffffffu)); }
template <int C, int KIND, class F> VJ_FI void columns(float* acc, float* xa, float* xb, const VjU4* q, float s, const F& ask) {
    if constexpr (C < int(kCols<KIND>)) {
        float w; if constexpr (KIND == 1) w = vj_i8<C & 3>(q[C >> 4][(C >> 2) & 3]) * s; else { const uint32_t u = q[C >> 2][C & 3]; __builtin_memcpy(&w, &u, 4); }
        VJ_DIAG_BAR(); mac<0>(acc[0], w, xa[C & 15]); mac<0>(acc[16], w, xb[C & 15]); VJ_DIAG_BAR();         // both without rotation first: DPP may read w only two instructions after it was written
        diag<1>(acc, w, xa[C & 15]); diag<1>(acc + 16, w, xb[C & 15]); VJ_DIAG_BAR(); ask(C); VJ_DIAG_BAR(); columns<C + 1, KIND>(acc, xa, xb, q, s, ask);
    }
}
template <int KIND> VJ_FI void product(const VjDiagArgs& a, uint32_t bx, uint32_t grp, uint32_t part, float* acc) {
    const uint32_t c0 = part * a.chunk, c1 = c0 + a.chunk < a.cols ? c0 + a.chunk : a.cols;
    const uint64_t w = a.w + (uint64_t)(grp % a.mats * a.rows + bx * 64u) * a.stride, xb = a.x + (uint64_t)grp * a.x_cols * 128u, sc = w + a.cols;
    float xs[2][16]; VjU4 r[kQ<KIND>]; uint32_t sw = 0;
VJ_DIAG_UNR for (int t = 0; t < 32; ++t) acc[t] = 0.f;
    { const uint32_t v = (own(0) & 15u) * 4u;
VJ_DIAG_UNR for (int c = 0; c < 16; ++c) xs[0][c] = ldv<float>(xb + c0 * 128ull, v, c * 128), xs[1][c] = ldv<float>(xb + c0 * 128ull, v, c * 128 + 64); }
    ask_w<KIND>(r, w, c0, a.stride); if constexpr (KIND == 1) sw = ask_s(sc, c0, a.stride);
    constexpr uint32_t L = kCols<KIND>;
#pragma nounroll
    for (uint32_t c = c0; c < c1; c += L) {
        VjU4 qc[kQ<KIND>]; if constexpr (KIND == 1) VJ_DIAG_UNR for (int i = 0; i < kQ<KIND>; ++i) qc[i] = r[i];
        VjU4* const q = KIND == 1 ? qc : r;
        const float s = KIND == 1 ? vj_h2f(sw) : 0.f; const bool more = c + L < c1;
        VJ_DIAG_BAR();
        columns<0, KIND>(acc, xs[0], xs[1], q, s, [&](int C) __attribute__((always_inline)) {             // a column used up makes room for the one 16 further on
            if (C % kAhead == kAhead - 1) { const uint32_t v = (own(0) & 15u) * 4u, f = c + C + 17u - kAhead, g = f < c1 ? f : c0; const uint64_t xn = xb + g * 128ull;       // past the end: any lines of ours
VJ_DIAG_UNR             for (int i = 0; i < kAhead; ++i) xs[0][(C + 1 - kAhead + i) & 15] = ldv<float>(xn, v, i * 128), xs[1][(C + 1 - kAhead + i) & 15] = ldv<float>(xn, v, i * 128 + 64); }
            if constexpr (KIND == 0) { if (C == 7 || C == 15) ask_w<0>(r, w, more ? c + L : c0, a.stride, C == 7 ? 0 : 2, 2); }     // the halves used up
            else if (C == int(L) / 2 - 1) { const uint32_t cn = more ? c + L : c0; ask_w<KIND>(r, w, cn, a.stride);
                { if (cn & 32u) sw >>= 16; else sw = ask_s(sc, cn, a.stride); } }
        });
    }
}
template <int KIND> VJ_FI void body(const VjDiagArgs& a, uint32_t bx, uint32_t by) {
    const uint32_t grp = by / a.chunks, part = by - grp * a.chunks; float acc[32]; product<KIND>(a, bx, grp, part, acc);
    const uint64_t tile = a.scratch + ((uint64_t)(grp * (a.rows >> 6) + bx) * a.chunks) * 8192u, o = tile + part * 8192u; const uint32_t vl = own(0) * 4u;
    typedef __attribute__((address_space(1))) float* Out;
VJ_DIAG_UNR for (int t = 0; t < 32; ++t) *reinterpret_cast<Out>(o + t * 256 + vl) = acc[t];
    uint32_t n = 0; const auto cnt = (__attribute__((address_space(1))) uint32_t*)a.count + (grp * (a.rows >> 6) + bx);
    __syncthreads();
    const uint32_t lane = own(0);
    if (lane == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n);
    if (n != a.chunks) return;
#pragma nounroll
    for (uint32_t h = 0; h < 32u; h += 16u) {                              // 16 tokens at a time, chunks in order
        float v[16], nx[16];
VJ_DIAG_UNR     for (int t = 0; t < 16; ++t) v[t] = 0.f, nx[t] = ldv<float>(tile + h * 256, vl, t * 256);
#pragma nounroll
        for (uint32_t k = 1; k <= a.chunks; ++k) {
            const uint32_t kn = k < a.chunks ? k : 0u;
VJ_DIAG_UNR         for (int t = 0; t < 16; ++t) { v[t] += nx[t]; nx[t] = ldv<float>(tile + kn * 8192ull + h * 256, vl, t * 256); }
        }
        const uint32_t k = lane & 15u; const uint64_t y = a.y + uint64_t(grp) * a.y_rows * 128u;
VJ_DIAG_UNR     for (int t = 0; t < 16; ++t) {
            const uint32_t row = bx * 64u + (lane & 48u) + ((k + t) & 15u), token = h + k;
            vj_st<float>(y + ((a.flags & 1u) ? token * a.y_rows + row : row * 32u + token) * 4u, v[t]);
        }
    }
    if (lane == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
}  // namespace vj_diag
#define VJ_DIAG_WAVE __attribute__((amdgpu_flat_work_group_size(64, 64), amdgpu_num_vgpr(84)))
extern "C" __global__ VJ_DIAG_WAVE void vj_hy41_pre_diag(VjHy41DiagArgs m) {
    using namespace vj_diag;
    uint32_t g = blockIdx.x, i = 0; uint64_t sc = m.scratch, cnt = m.count;
#pragma nounroll
    for (;; ++i) {
        const uint32_t rb = m.rows[i] >> 6, K = (m.cols + m.chunk[i] - 1u) / m.chunk[i], n = rb * m.groups * K;
        if (g < n || i + 1u >= m.n_out) break;
        g -= n; sc += uint64_t(n) * 8192u; cnt += uint64_t(rb) * m.groups * 4u;
    }
    const uint32_t rb = m.rows[i] >> 6, K = (m.cols + m.chunk[i] - 1u) / m.chunk[i], line = g / rb, bx = g - line * rb;
    if (line >= m.groups * K) return;
    const VjDiagArgs a{m.w[i], m.x, m.y[i], sc, cnt, m.cols, m.rows[i], m.groups, m.stride[i], m.chunk[i], K, m.flags[i], m.mats, m.x_cols, m.y_rows[i]};
    if (m.kind[i] == 0u) { body<0>(a, bx, line); return; }
    body<1>(a, bx, line);
}
#undef VJ_DIAG_UNR
#undef VJ_DIAG_BAR
#endif
