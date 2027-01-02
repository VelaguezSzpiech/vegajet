// SPDX-License-Identifier: AGPL-3.0-only
// Batched sparse layers from position 2048 on: core/hy41_far_pre.hpp.
#include "ops/kernels/hy41/vj_hy41_attn_common.hiph"
#include "core/hy41_far_pre.hpp"
#include "ops/kernels/hy41/vj_hy41_best.hiph"
#include "ops/kernels/hy41/vj_hy41_far_screen.hiph"
using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;
#define KERNEL(threads) extern "C" __global__ __launch_bounds__(threads, 1) void
#define IDS() const uint32_t t = __builtin_amdgcn_workitem_id_x(), lane = t & 63u, w = __builtin_amdgcn_readfirstlane(t >> 6), gx = __builtin_amdgcn_workgroup_id_x(), gy = __builtin_amdgcn_workgroup_id_y(); (void)lane, (void)w, (void)gx, (void)gy
namespace {
typedef uint32_t w2 __attribute__((ext_vector_type(2), aligned(4)));
DI _Float16 half_of(uint32_t u) { return __builtin_bit_cast(_Float16, uint16_t(u)); }
}  // namespace

KERNEL(256) vj_hy41_pre_far_keys(far::PreKeysKA a) {
    IDS(); __shared__ float part[4][4], q[128];
    const uint32_t pos = a.pos + gx * kPool, tile = key_row(pos / kPool);
    if (!far::holds_key(pos, a.card)) return;
    const float k = t < 128u ? gp<const float>(a.from)[gx * kIdxDim + t] : 0.f;
    if (t < 128u) gp<float>(a.keys)[uint64_t(tile) * kIdxDim + t] = k;
    far_screen(a.screen + uint64_t(tile) * kScreenBytes, k, t, w, part, q);
}

KERNEL(1024) vj_hy41_pre_far_query(far::PreQueryKA a) {      // a wave a head. Head weights: row j of the matrix with cur of the row; the last 64 values of each head turn; int8 copy for the screen
    IDS(); __shared__ float turned[kIdxHeads * kRot]; const uint32_t m = gy;
    const uint64_t row = a.w + w * (kDim * 4ull), x = a.cur + (uint64_t(m >> 5) * kDim * 32u + (m & 31u)) * 4u;
    float s = 0.f;
    #pragma unroll 4
    for (uint32_t c = 0; c < kDim; c += 64u) s = __builtin_fmaf(gp<const float>(row)[c + lane], gp<const float>(x)[uint64_t(c + lane) * 32u], s);
    s = wave_sum(s);
    if (!lane) gp<float>(a.iw)[m * kIdxHeads + w] = s;
    if (t < kIdxHeads * (kRot / 2u)) {
        const uint32_t i = t & 31u, h = t >> 5; const G<float> v = gp<float>(a.iq) + (uint64_t(m) * kIdxHeads + h) * kIdxDim + (kIdxDim - kRot) + 2u * i; const G<const float> cs = gp<const float>(a.rope) + m * kRot + 2u * i;
        const float p = v[0], q = v[1], co = cs[0], si = cs[1], y0 = p * co - q * si, y1 = q * co + p * si;
        v[0] = y0, v[1] = y1; turned[h * kRot + 2u * i] = y0, turned[h * kRot + 2u * i + 1u] = y1;
    }
    __syncthreads();
    const float q0 = gp<const float>(a.iq)[(uint64_t(m) * kIdxHeads + w) * kIdxDim + lane], q1 = turned[w * kRot + lane];
    const float top = wave_max(fmaxf(__builtin_fabsf(q0), __builtin_fabsf(q1))), step = top > 0.f ? top / 127.f : 1.f;
    uint32_t b0 = (uint32_t(int(__builtin_rintf(q0 / step))) & 255u) << (8u * (lane & 3u)), b1 = (uint32_t(int(__builtin_rintf(q1 / step))) & 255u) << (8u * (lane & 3u));
    b0 |= vjlane::xr<1>(b0), b0 |= vjlane::xr<2>(b0), b1 |= vjlane::xr<1>(b1), b1 |= vjlane::xr<2>(b1);
    const G<uint32_t> to = gp<uint32_t>(a.q8) + (uint64_t(m) * kIdxHeads + w) * (kIdxDim / 4u);
    if (!(lane & 3u)) to[lane / 4u] = b0, to[16u + lane / 4u] = b1;
    if (!lane) gp<float>(a.q8 + uint64_t(a.N) * kIdxHeads * kIdxDim)[m * kIdxHeads + w] = s * step * 0.022097086912079608f;      // 1 / sqrt(2048)
}

// A lane is a pool: the 128 bytes of its key stay in registers while 16 rows x 16 heads pass by as scalars. The words of the next head are on their way during the second half of one.
KERNEL(256) vj_hy41_pre_far_score(far::PreScoreKA a) {
    typedef uint32_t u16v __attribute__((ext_vector_type(16), aligned(4)));
    IDS(); const uint32_t i = gx * 256u + w * 64u + lane; const bool on = i < a.n;
    const uint32_t j = on ? i : 0u, tile = j < a.n0 ? a.t0 + j : a.t1 + j - a.n0, pool = pool_at(tile, a.card);
    if (gx * 256u + w * 64u >= a.n) return;
    const uint64_t rec = a.screen + uint64_t(tile) * kScreenBytes; u4 k[8];
    UN for (uint32_t c = 0; c < 8u; c++) k[c] = ld<u4>(rec + 16u * c);
    const float scale = ld<float>(rec + 128u);
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll 1
    for (uint32_t r = 0; r < far::kScoreRows; r++) {
        const uint32_t m = gy * far::kScoreRows + r; float s = 0.f; uint64_t from = a.q8 + uint64_t(m) * (kIdxHeads * kIdxDim); HIDE_S(from);
        const f16v ws = sc<f16v>(a.q8 + uint64_t(a.N) * kIdxHeads * kIdxDim + m * (kIdxHeads * 4ull));
        u16v q = sc<u16v>(from), p = sc<u16v>(from + 64u);
        UN for (uint32_t h = 0; h < kIdxHeads; h++) {
            int x = 0;
            UN for (int c = 0; c < 16; c++) x = __builtin_amdgcn_sdot4(k[c / 4][c & 3], q[c], x, false);
            __builtin_amdgcn_sched_barrier(0);
            const u16v p0 = p; if (h + 1u < kIdxHeads) q = sc<u16v>(from + (h + 1u) * 128u), p = sc<u16v>(from + (h + 1u) * 128u + 64u);
            __builtin_amdgcn_sched_barrier(0);
            UN for (int c = 0; c < 16; c++) x = __builtin_amdgcn_sdot4(k[4 + c / 4][c & 3], p0[c], x, false);
            s = __builtin_fmaf(float(x > 0 ? x : 0), ws[h], s); HIDE_V(s);
            __builtin_amdgcn_sched_barrier(0);
        }
        if (on) gp<float>(a.score)[uint64_t(m) * a.stride + i] = pool < (a.pos + m) / kPool ? s * scale : -__builtin_inff();
    }
}

// The picked pools of the own part once more in FP32. A lane is a cell.
KERNEL(256) vj_hy41_pre_far_exact(far::PreExactKA a) {
    IDS(); const uint32_t m = gy; const G<float> cell = gp<float>(a.cells) + uint64_t(m) * kDim + (a.card * far::kPart + gx * 256u + t) * 2u;
    const float id = cell[1]; const bool on = id > 0.f; const uint64_t key = a.keys + uint64_t(key_row(on ? uint32_t(id) - 1u : 0u)) * (kIdxDim * 4u);
    float d[kIdxHeads] = {};
    #pragma unroll 1
    for (uint32_t c = 0; c < 8u; c++) {
        f4 k[4]; UN for (uint32_t e = 0; e < 4u; e++) k[e] = ld<f4>(key + 64u * c + 16u * e);
        UN for (uint32_t h = 0; h < kIdxHeads; h++) { const f16v v = sc<f16v>(again(a.iq) + (uint64_t(m) * kIdxHeads + h) * (kIdxDim * 4u) + 64u * c); UN for (uint32_t e = 0; e < 16u; e++) d[h] = __builtin_fmaf(v[e], k[e / 4u][e & 3u], d[h]); HIDE_V(d[h]); __builtin_amdgcn_sched_barrier(0); }
    }
    float s = 0.f; const f16v ws = sc<f16v>(a.iw + m * (kIdxHeads * 4ull));
    UN for (uint32_t h = 0; h < kIdxHeads; h++) s += ws[h] * fmaxf(d[h], 0.f);
    if (on) cell[0] = s * 0.022097086912079608f;
}

// The best 511 of a card's part, higher than -inf, ties to the lower candidate; those above the last value first, then the ones equal to it, each lowest candidate first.
KERNEL(256) vj_hy41_pre_far_pick(far::PrePickKA a) {
    constexpr uint32_t kWords = 2816u;                                      // 90,112 candidates
    IDS(); __shared__ uint32_t hist[2048], mark[2][kWords];
    const uint32_t m = gy; const G<const float> score = gp<const float>(a.score) + uint64_t(m) * a.stride; const G<float> out = gp<float>(a.out) + uint64_t(m) * kDim;
    UN for (uint32_t i = 0; i < kDim / 256u; i++) if (i / 4u != a.card) out[i * 256u + t] = 0.f;
    uint32_t real = 0u, total;                                              // pools this row may see
    #pragma unroll 1
    for (uint32_t i = t; i < a.n; i += 256u) real += score[i] != -__builtin_inff();
    prefix256(real, t, total);
    #pragma unroll 1
    for (uint32_t i = t; i < kWords; i += 256u) mark[0][i] = 0u, mark[1][i] = 0u;
    __syncthreads();
    const uint32_t want = total < kPick ? total : kPick; uint32_t need = want, equal = 0u, above = 0u;
    if (want && a.n <= kWords * 32u) {
        const uint32_t cut = kth_best([&](uint32_t i) { return ordered(score[i]); }, a.n, need, equal, hist);
        above = want - need;
        #pragma unroll 1
        for (uint32_t i = t; i < a.n; i += 256u) { const uint32_t u = ordered(score[i]); if (u >= cut) __atomic_fetch_or(&mark[u == cut][i / 32u], 1u << (i & 31u), __ATOMIC_RELAXED); }
        __syncthreads();
        uint32_t at = 0u;
        #pragma unroll 1
        for (uint32_t e = 0; e < 2u; e++) {
            const uint32_t most = e ? want : above; at = e ? above : 0u;
            #pragma unroll 1
            for (uint32_t b = 0; b * 32u < a.n; b += 256u) {
                uint32_t bits = b + t < kWords ? mark[e][b + t] : 0u, sum, k = at + prefix256(uint32_t(__builtin_popcount(bits)), t, sum);
                while (bits) {
                    const uint32_t i = (b + t) * 32u + uint32_t(__builtin_ctz(bits)); bits &= bits - 1u;
                    if (k < most) { const uint32_t tile = i < a.n0 ? a.t0 + i : a.t1 + i - a.n0; const G<float> to = out + (a.card * far::kPart + k) * 2u; to[0] = score[i], to[1] = float(pool_at(tile, a.card) + 1u); }
                    k++;
                }
                at += sum;
            }
        }
    }
    UN for (uint32_t i = 0; i < 2u; i++) { const uint32_t k = i * 256u + t; if (k >= want) { const G<float> to = out + (a.card * far::kPart + k) * 2u; to[0] = 0.f, to[1] = 0.f; } }
}

// The three parts, added: the 511 best, ties to the lower pool, in the order of the table (the same on every card), then the own pool.
KERNEL(256) vj_hy41_pre_far_merge(far::PreMergeKA a) {
    IDS(); constexpr uint32_t all = 3u * far::kPart;
    __shared__ uint32_t hist[2048], score[all], pool[all];
    const uint32_t m = gy, own = (a.pos + m) / kPool; const G<const float> in = gp<const float>(a.in) + uint64_t(m) * kDim;
    UN for (uint32_t b = 0; b < all / 256u; b++) { const uint32_t i = b * 256u + t; const float s = in[2u * i], p = in[2u * i + 1u]; pool[i] = p > 0.f ? uint32_t(p) - 1u : kNoPool, score[i] = p > 0.f ? ordered(s) : 0u; }
    __syncthreads();
    uint32_t need = kPick, equal;
    const uint32_t cut = kth_best([&](uint32_t i) { return score[i]; }, all, need, equal, hist);
    uint32_t put = 0u;
    #pragma unroll 1
    for (uint32_t b = 0; b < all / 256u; b++) {
        const uint32_t i = b * 256u + t; bool on = score[i] > cut;
        if (score[i] == cut) { uint32_t lower = 0u; if (equal != need) for (uint32_t k = 0; k < all; k++) lower += score[k] == cut && pool[k] < pool[i]; on = lower < need; }
        uint32_t sum; const uint32_t k = put + prefix256(on, t, sum);
        if (on && k < kPick) gp<uint32_t>(a.sel)[m * kTopPools + k] = pool[i];
        put += sum;
    }
    if (!t) gp<uint32_t>(a.sel)[m * kTopPools + kPick] = own;
}

namespace {
// The four values of value v (of 576) of a pool. raw: what was read; uniform: whether the pool lies in the fp16 home, scales of the group.
struct Raw { uint32_t lo, hi; };
// Value groups c0, c0 + 1, .. (64 values each) of one pool into x. One address for each half, the group is a fixed distance: few registers.
template <uint32_t F, uint32_t C> DI void fetch(uint64_t rec, bool home, uint32_t c0, uint32_t lane, Raw (&x)[C]) {
    if (home) { const uint64_t p = rec + c0 * 512u + lane * 8u; UN for (uint32_t c = 0; c < C; c++) x[c] = {ld<uint32_t>(p + 512u * c), ld<uint32_t>(p + 512u * c + 4u)}; return; }
    if (F == far::kFar8) { const uint64_t p = rec + c0 * 256u + lane * 4u; UN for (uint32_t c = 0; c < C; c++) x[c].lo = x[c].hi = ld<uint32_t>(p + 256u * c); return; }
    const uint32_t hs = F == far::kFar6 ? 64u : 32u; const uint64_t p = rec + c0 * 128u + (lane * 2u & ~3u), q = rec + kKvRank * 2u + c0 * hs + (F == far::kFar6 ? lane & ~3u : lane >> 1 & ~3u);
    UN for (uint32_t c = 0; c < C; c++) if (C == 1u || c < 8u) x[c] = {ld<uint32_t>(p + 128u * c), ld<uint32_t>(q + hs * c)}; else x[c].lo = x[c].hi = ld<uint32_t>(rec + far::rotary_at(F) + lane * 4u);
}
template <uint32_t F, bool HOME, bool ROTARY> DI void values(Raw x, uint32_t lane, uint64_t scale, float (&y)[4]) {
    if (HOME) { y[0] = float(half_of(x.lo)), y[1] = float(half_of(x.lo >> 16)), y[2] = float(half_of(x.hi)), y[3] = float(half_of(x.hi >> 16)); return; }
    const w2 s = sc<w2>(scale); const float f[4] = {float(half_of(s.x)), float(half_of(s.x >> 16)), float(half_of(s.y)), float(half_of(s.y >> 16))};
    if (F == far::kFar8 || ROTARY) { UN for (uint32_t r = 0; r < 4u; r++) y[r] = float(int32_t(int8_t(x.lo >> (8u * r)))) * f[r]; return; }
    const uint32_t l = x.lo >> (16u * (lane & 1u)), h = F == far::kFar6 ? x.hi >> (8u * (lane & 3u)) : x.hi >> (4u * (lane & 7u));
    UN for (uint32_t r = 0; r < 4u; r++) y[r] = F == far::kFar6 ? float(int32_t((l >> (4u * r) & 15u) | (h >> (2u * r) & 3u) << 4) - 32) * f[r] : float(int32_t((l >> (4u * r) & 15u) | (h >> r & 1u) << 4) - 16) * f[r];
}
// Two sums under way in one register: the even lanes carry x, the odd ones y (D = 1; the same at distance D).
template <uint32_t D> DI float both(float x, float y, uint32_t lane) { const bool o = lane & D; const float own = o ? y : x, other = o ? x : y; return own + vjlane::xr<D>(other); }
// Sixteen sums over the wave: lane l holds sum l & 15.
DI float sums16(float (&s)[16], uint32_t lane) {
    float a[8], b[4];
    UN for (uint32_t i = 0; i < 8u; i++) a[i] = both<1>(s[2u * i], s[2u * i + 1u], lane);
    UN for (uint32_t i = 0; i < 4u; i++) b[i] = both<2>(a[2u * i], a[2u * i + 1u], lane);
    float r = both<8>(both<4>(b[0], b[1], lane), both<4>(b[2], b[3], lane), lane);
    r += vjlane::xr<16>(r); r += vjlane::xr<32>(r); return r;
}
constexpr uint32_t kWith = far::kAttendHeads;                                  // heads of one group: every pool is unpacked once for all of them
template <uint32_t F> DI void attend(const far::PreAttendKA& a, float (&sc4)[kTopPositions * kWith], float (&wm)[8u * kWith]) {
    IDS(); const uint32_t h0 = gx * kWith, m = gy, pos = a.pos + m, n = kPick * kPool + pos % kPool + 1u;
    const uint64_t g0 = uint64_t(m >> 5) * a.nh, sel = a.sel + m * (kTopPools * 4ull);
    const auto head = [&](uint32_t k) { return h0 + k < a.nh ? h0 + k : h0; };      // the last group may have fewer: its spare places work on the first head and write nothing
    const auto place = [&](uint32_t i, bool& home) { const uint32_t p = sc<uint32_t>(again(sel) + i * 4ull); home = p < far::kFirstPool; return home ? a.home + p * far::kTileBytes : a.packed + uint64_t(p - far::kFirstPool) * far::record(F); };
    float qv[kWith][9], sink[kWith], best[kWith];
    UN for (uint32_t k = 0; k < kWith; k++) {
        const uint64_t q = a.qh + ((g0 + head(k)) * kKvRow * 32u + (m & 31u)) * 4u;
        UN for (uint32_t c = 0; c < 9u; c++) qv[k][c] = gp<const float>(q)[uint64_t(c * 64u + lane) * 32u] * (1.f / 16.f);
        best[k] = sink[k] = sc<float>(a.sinks + head(k) * 4ull);
    }
    float most = -__builtin_inff();                                         // lane l: head l >> 2 & 3
    #pragma unroll 1
    for (uint32_t i = w; i < kTopPools; i += 8u) {
        bool home; const uint64_t rec = place(i, home); Raw x[9]; fetch<F>(rec, home, 0u, lane, x);
        __builtin_amdgcn_sched_barrier(0);
        float s[4u * kWith] = {};
        const auto add = [&](uint32_t c, const float (&y)[4]) __attribute__((always_inline)) { UN for (uint32_t k = 0; k < kWith; k++) UN for (uint32_t r = 0; r < 4u; r++) s[k * 4u + r] = __builtin_fmaf(qv[k][c], y[r], s[k * 4u + r]); HIDE_V(s[0]); };
        if (home) { UN for (uint32_t c = 0; c < 9u; c++) { float y[4]; values<F, true, false>(x[c], lane, 0u, y); add(c, y); __builtin_amdgcn_sched_barrier(0); } }
        else { UN for (uint32_t c = 0; c < 9u; c++) { float y[4]; if (c < 8u) values<F, false, false>(x[c], lane, rec + far::body(F) + c * 8u, y); else values<F, false, true>(x[c], lane, rec + far::body(F) + c * 8u, y); add(c, y); __builtin_amdgcn_sched_barrier(0); } }
        const float v = sums16(s, lane); const uint32_t j = i * kPool + (lane & 3u);
        if (lane < 16u) { sc4[(lane >> 2) * kTopPositions + j] = v; most = j < n ? fmaxf(most, v) : most; }
    }
    { float x = fmaxf(most, vjlane::xr<1>(most)); x = fmaxf(x, vjlane::xr<2>(x)); if (lane < 16u && !(lane & 3u)) wm[w * kWith + (lane >> 2)] = x; }
    __syncthreads();
    float top[kWith], z[kWith], inv[kWith];
    UN for (uint32_t k = 0; k < kWith; k++) top[k] = sink[k]; UN for (uint32_t q = 0; q < 8u; q++) UN for (uint32_t k = 0; k < kWith; k++) top[k] = fmaxf(top[k], wm[q * kWith + k]);
    __syncthreads();
    UN for (uint32_t k = 0; k < kWith; k++) {
        __builtin_amdgcn_sched_barrier(0); z[k] = 0.f;
        UN for (uint32_t i = 0; i < 4u; i++) { const uint32_t j = i * 512u + t; const float e = j < n ? __builtin_expf(sc4[k * kTopPositions + j] - top[k]) : 0.f; sc4[k * kTopPositions + j] = e, z[k] += e; }
        z[k] = wave_sum(z[k]); if (!lane) wm[w * kWith + k] = z[k];
    }
    __syncthreads();
    UN for (uint32_t k = 0; k < kWith; k++) { float x = __builtin_expf(sink[k] - top[k]); UN for (uint32_t q = 0; q < 8u; q++) x += wm[q * kWith + k]; inv[k] = 1.f / x; }
    float v[kWith] = {};
    #pragma unroll 1
    for (uint32_t i = 0; i < kTopPools; i += 4u) {                          // four pools under way, value group w
        bool home[4]; uint64_t rec[4]; Raw x[4][1];
        UN for (uint32_t e = 0; e < 4u; e++) rec[e] = place(i + e, home[e]);
        UN for (uint32_t e = 0; e < 4u; e++) fetch<F>(rec[e], home[e], w, lane, x[e]);
        __builtin_amdgcn_sched_barrier(0);
        UN for (uint32_t e = 0; e < 4u; e++) {
            __builtin_amdgcn_sched_barrier(0); float p[kWith][4]; UN for (uint32_t k = 0; k < kWith; k++) UN for (uint32_t r = 0; r < 4u; r++) p[k][r] = sc4[k * kTopPositions + (i + e) * kPool + r];
            float y[4]; if (home[e]) values<F, true, false>(x[e][0], lane, 0u, y); else values<F, false, false>(x[e][0], lane, rec[e] + far::body(F) + w * 8u, y);
            UN for (uint32_t k = 0; k < kWith; k++) UN for (uint32_t r = 0; r < 4u; r++) v[k] = __builtin_fmaf(p[k][r], y[r], v[k]);
            settle(v);
        }
    }
    UN for (uint32_t k = 0; k < kWith; k++) if (h0 + k < a.nh) {
        const G<float> out = gp<float>(a.lat) + (g0 + h0 + k) * kKvRank * 32u + (m & 31u);
        out[uint64_t(t) * 32u] = v[k] * inv[k];
    }
}
}  // namespace
KERNEL(512) vj_hy41_pre_far_attend8(far::PreAttendKA a) { __shared__ float s[kTopPositions * kWith], wm[8u * kWith]; attend<far::kFar8>(a, s, wm); }
KERNEL(512) vj_hy41_pre_far_attend6(far::PreAttendKA a) { __shared__ float s[kTopPositions * kWith], wm[8u * kWith]; attend<far::kFar6>(a, s, wm); }
KERNEL(512) vj_hy41_pre_far_attend5(far::PreAttendKA a) { __shared__ float s[kTopPositions * kWith], wm[8u * kWith]; attend<far::kFar5>(a, s, wm); }
