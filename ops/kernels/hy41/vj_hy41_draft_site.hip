// SPDX-License-Identifier: AGPL-3.0-only
// Sum over the cards and the norm behind it, three rows of the draft block in one launch. Layout and roles: core/hy41_draft_site.hpp.
#include "ops/kernels/hy41/vj_hy41_draft_common.hiph"
#include "ops/kernels/hy41/vj_hy41_lines.hiph"
#include "core/hy41_draft_site.hpp"
using namespace vegajet::hy41;
using namespace vegajet::hy41::draft;
namespace {
typedef float S4 __attribute__((vector_size(16)));
__device__ __forceinline__ uint32_t one(uint32_t v) {              // the same in all lanes of a wave
#ifdef HY41_EMU
    return v;
#else
    return __builtin_amdgcn_readfirstlane(v);
#endif
}
struct Box { U4 q[4]; };                                          // this lane's quarters: three lines of its own values, one of the values that a check displaced
__device__ __forceinline__ bool box_ok(const Box& b, uint32_t quarter, bool extra, uint32_t tag) {
    bool ok = true;
    UNROLL for (uint32_t k = 0; k < 4u; ++k) ok = (line_valid(quarter, b.q[k], tag) || (k == 3u && !extra)) && ok;
    return ok;
}
// All lines of one box, or of two asked for together; again until they are there, 0.2 s at most (on the emulator once).
__device__ __forceinline__ bool take(uint64_t ra, uint64_t rb, bool two, uint32_t quarter, bool extra, uint32_t tag, Box& a, Box& b) {
#ifdef HY41_EMU
    for (uint32_t k = 0; k < 4u; ++k) { a.q[k] = *reinterpret_cast<const U4*>(ra + k * 1024u); b.q[k] = two ? *reinterpret_cast<const U4*>(rb + k * 1024u) : a.q[k]; }
    const bool x = box_ok(a, quarter, extra, tag), y = box_ok(b, quarter, extra, tag);
    return whole_wave(x && y);
#else
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
    for (;;) {
        if (two) {
            asm volatile("global_load_dwordx4 %0, %8, off glc slc\n\tglobal_load_dwordx4 %1, %8, off offset:1024 glc slc\n\tglobal_load_dwordx4 %2, %8, off offset:2048 glc slc\n\tglobal_load_dwordx4 %3, %8, off offset:3072 glc slc\n\t"
                         "global_load_dwordx4 %4, %9, off glc slc\n\tglobal_load_dwordx4 %5, %9, off offset:1024 glc slc\n\tglobal_load_dwordx4 %6, %9, off offset:2048 glc slc\n\tglobal_load_dwordx4 %7, %9, off offset:3072 glc slc\n\ts_waitcnt vmcnt(0)"
                         : "=&v"(a.q[0]), "=&v"(a.q[1]), "=&v"(a.q[2]), "=&v"(a.q[3]), "=&v"(b.q[0]), "=&v"(b.q[1]), "=&v"(b.q[2]), "=&v"(b.q[3]) : "v"(ra), "v"(rb) : "memory");
        } else {
            asm volatile("global_load_dwordx4 %0, %4, off glc slc\n\tglobal_load_dwordx4 %1, %4, off offset:1024 glc slc\n\tglobal_load_dwordx4 %2, %4, off offset:2048 glc slc\n\tglobal_load_dwordx4 %3, %4, off offset:3072 glc slc\n\ts_waitcnt vmcnt(0)"
                         : "=&v"(a.q[0]), "=&v"(a.q[1]), "=&v"(a.q[2]), "=&v"(a.q[3]) : "v"(ra) : "memory");
        }
        bool ok = box_ok(a, quarter, extra, tag);                   // all four lanes of a line take part in every look: no short cut
        if (two) { const bool y = box_ok(b, quarter, extra, tag); ok = ok && y; }
        if (whole_wave(ok)) return true;
        if (__builtin_amdgcn_s_memrealtime() - start > 5000000ull) return false;
    }
#endif
}
__device__ __forceinline__ void put(uint64_t to, const float (&v)[4][4], uint32_t quarter, bool extra, uint32_t tag, uint64_t also = 0) {
    UNROLL for (uint32_t k = 0; k < 4u; ++k) {
        const U4 q = make_quarter(quarter, v[k][0], v[k][1], v[k][2], v[k][3], tag);
        if (k < 3u || extra) { put_cell(to + k * 1024u, q); if (also) put_cell(also + k * 1024u, q); }
    }
}
// The card's own part in the places of the lines. Number n + i of the displaced values: lane 4 * (number / 3) + 3, k = number % 3, last word.
__device__ __forceinline__ void own_part(uint64_t row, uint32_t c, uint32_t lane, uint32_t n, bool extra, float (&v)[4][4]) {
    UNROLL for (uint32_t k = 0; k < 3u; ++k) { const S4 q = gp<const S4>(row)[c * 64u + lane + 256u * k]; UNROLL for (uint32_t i = 0; i < 4u; ++i) v[k][i] = q[i]; }
    UNROLL for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t at = n + i; const bool has = extra && at < kDraftSiteSpare && !(i == 3u && (lane & 3u) == 3u);
        const float q = gp<const float>(row)[has ? (c * 64u + 4u * (at / 3u) + 3u + 256u * (at % 3u)) * 4u + 3u : 0u];
        v[3][i] = has ? q : 0.0f;
    }
}
// Card order: (0 + 1) + 2. Only cards 0 and 2 add; a: the lower peer, b: the higher one.
__device__ __forceinline__ void add_parts(uint32_t me, const Box& a, const Box& b, float (&v)[4][4]) {
    UNROLL for (uint32_t k = 0; k < 4u; ++k) {
        const float u[4] = {cell_float(a.q[k].x), cell_float(a.q[k].y), cell_float(a.q[k].z), cell_float(a.q[k].w)}, w[4] = {cell_float(b.q[k].x), cell_float(b.q[k].y), cell_float(b.q[k].z), cell_float(b.q[k].w)};
        UNROLL for (uint32_t i = 0; i < 4u; ++i) v[k][i] = me == 0u ? (v[k][i] + u[i]) + w[i] : (u[i] + w[i]) + v[k][i];
    }
}
__device__ __forceinline__ float wave_sum(float q) { UNROLL for (uint32_t d = 32u; d; d >>= 1) q += __shfl_xor(q, d); return q; }     // as sum256v of the norms: 32 .. 1, then (0 + 1) + (2 + 3)
}  // namespace

extern "C" __global__ __launch_bounds__(kDraftSiteThreads, 1) __attribute__((amdgpu_num_vgpr(84))) void vj_hy41_draft_site(DraftSiteKA a) {
    __shared__ float spare[kDraftSiteWaves][64], red[kDraftSiteWaves], red2[kDraftSiteWaves];
    __shared__ uint32_t bad[kDraftSiteWaves];
    const uint32_t wave = one(threadIdx.x >> 6), lane = threadIdx.x & 63u, quarter = lane & 3u, c = wave & 3u, hub = draft_site_hub(c), me = a.card;
    if (a.rows != kDraftSiteRows) return;
    const bool extra = lane < 16u, adds = hub == me;
    const uint32_t n = (lane >> 2) * kLineValues + quarter * 4u;
    const uint64_t row = uint64_t(wave >> 2) * kDim * 4u, own = a.x + row, line = uint64_t(wave) * kDraftSiteWaveBytes + lane * 16u;
    const uint32_t before = one(*gp<const volatile uint32_t>(a.status));                    // an earlier exchange failed: nothing to wait for
    float v[4][4]; Box p, q;
    if (blockIdx.x == 0u) {
        if (before) return;
        own_part(own, c, lane, n, extra, v);
        if (!adds) { put((hub == 0u ? a.tx[0] : a.tx[2]) + line, v, quarter, extra, a.tag); return; }
        if (!take((me == 0u ? a.rx[1] : a.rx[0]) + line, (me == 0u ? a.rx[2] : a.rx[1]) + line, true, quarter, extra, a.tag, p, q)) { if (lane == 0u) *gp<uint32_t>(a.status) = 1u; return; }
        add_parts(me, p, q, v);
        put((me == 0u ? a.tx[1] : a.tx[0]) + line, v, quarter, extra, draft_site_sum_tag(a.tag), (me == 0u ? a.tx[2] : a.tx[1]) + line);
        return;
    }
    const uint32_t j = c * 64u + lane;
    S4 r[3], post[3];                                                                      // asked for before the wait
    UNROLL for (uint32_t k = 0; k < 3u; ++k) r[k] = gp<const S4>(a.residual + row)[j + 256u * k];
    bool ok = !before;
    if (adds) {
        own_part(own, c, lane, n, extra, v);
        if (ok) ok = take((me == 0u ? a.rx[1] : a.rx[0]) + line, (me == 0u ? a.rx[2] : a.rx[1]) + line, true, quarter, extra, a.tag, p, q);
        if (ok) add_parts(me, p, q, v);
    } else {
        if (ok) ok = take((hub == 0u ? a.rx[0] : a.rx[2]) + line, 0u, false, quarter, extra, draft_site_sum_tag(a.tag), p, p);
        UNROLL for (uint32_t k = 0; k < 4u; ++k) v[k][0] = ok ? cell_float(p.q[k].x) : 0.0f, v[k][1] = ok ? cell_float(p.q[k].y) : 0.0f, v[k][2] = ok ? cell_float(p.q[k].z) : 0.0f, v[k][3] = ok ? cell_float(p.q[k].w) : 0.0f;
    }
    UNROLL for (uint32_t i = 0; i < 4u; ++i) spare[wave][extra && !(quarter == 3u && i == 3u) ? n + i : 63u] = v[3][i];      // displaced values back to their lanes
    wave_wrote();
    UNROLL for (uint32_t k = 0; k < 3u; ++k) { const float s = spare[wave][3u * (lane >> 2) + k]; v[k][3] = quarter == 3u ? s : v[k][3]; }
    if (lane == 0u) bad[wave] = ok ? 0u : 1u;
    UNROLL for (uint32_t k = 0; k < 3u; ++k) post[k] = gp<const S4>(a.w_post ? a.w_post : a.w_next)[j + 256u * k];      // the lines are gone from the registers; the sums below hide the trip
    const uint32_t first = wave & ~3u;
    if (a.w_post) {
        float s = 0.0f;
        UNROLL for (uint32_t k = 0; k < 3u; ++k) UNROLL for (uint32_t i = 0; i < 4u; ++i) s = fmaf(v[k][i], v[k][i], s);
        s = wave_sum(s);
        if (lane == 0u) red[wave] = s;
        __syncthreads();
        const float scale = rsqrtf(((red[first] + red[first + 1u]) + (red[first + 2u] + red[first + 3u])) / float(kDim) + kRmsEps);
        UNROLL for (uint32_t k = 0; k < 3u; ++k) UNROLL for (uint32_t i = 0; i < 4u; ++i) v[k][i] = (v[k][i] * scale) * post[k][i];
        UNROLL for (uint32_t k = 0; k < 3u; ++k) post[k] = gp<const S4>(a.w_next)[j + 256u * k];
    }
    float s = 0.0f;
    UNROLL for (uint32_t k = 0; k < 3u; ++k) UNROLL for (uint32_t i = 0; i < 4u; ++i) { v[k][i] = v[k][i] + r[k][i]; s = fmaf(v[k][i], v[k][i], s); }
    s = wave_sum(s);
    if (lane == 0u) red2[wave] = s;
    __syncthreads();
    uint32_t wrong = 0u;
    UNROLL for (uint32_t w = 0; w < kDraftSiteWaves; ++w) wrong |= bad[w];
    if (one(wrong)) { if (threadIdx.x == 0u) *gp<uint32_t>(a.status) = 1u; return; }        // all three rows or none: nothing has been written yet
    const float scale = rsqrtf(((red2[first] + red2[first + 1u]) + (red2[first + 2u] + red2[first + 3u])) / float(kDim) + kRmsEps);
    UNROLL for (uint32_t k = 0; k < 3u; ++k) {
        S4 o, t;
        UNROLL for (uint32_t i = 0; i < 4u; ++i) o[i] = (v[k][i] * scale) * post[k][i], t[i] = v[k][i];
        gp<S4>(a.out + row)[j + 256u * k] = o;
        if (a.residual_out) gp<S4>(a.residual_out + row)[j + 256u * k] = t;
    }
}
