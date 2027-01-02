// SPDX-License-Identifier: AGPL-3.0-only
// Expert down for k = 1..4 rows, weights in tiles of 64 output rows; each row has the bits of vj_hy41_down_rows_*. Arguments: vj_hy41_down_rt_abi.hpp.
// TASK: distinct expert x tile x block of 256 columns, for ALL rows the expert serves: weights read once and decoded once. A wave runs a fixed list of tasks
// one after the other (task u + waves * n), the next task's first weights and activations are asked for before the last sums of this one.
// Activations: scalar, x and boost of the k-row gate/up kernel as they are. The wave that completes a tile adds it up; nobody waits for another group.
// The tables of weights, the products and the order of the sums are those of vj_hy41_down_sl.hip.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "core/ggml_iq_tables.hpp"
#include "ops/kernels/hy41/vj_hy41_down_rt_abi.hpp"
#ifndef VJ_HY_FMT                                                           // 23 IQ4_XS, 21 IQ3_S, 18 IQ3_XXS
#define VJ_HY_FMT 23
#endif
#ifndef VJ_HY_NAME
#define VJ_HY_NAME vj_hy41_down_rt_23
#endif
#ifndef VJ_HY_VGPR
#define VJ_HY_VGPR 84
#endif
using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;
#define UNR _Pragma("unroll")
#define BAR() __builtin_amdgcn_sched_barrier(0)
namespace {
constexpr uint32_t F = VJ_HY_FMT, kG = kDownRtGroups, kAll = kG * kDownRtWaves, kTile = down_rt_tile(F);
constexpr uint32_t kHead = F == 23u ? 512u : F == 21u ? 896u : 128u, kQuarter = F == 23u ? 2048u : 1536u;     // bytes: scales and factors of a tile, weights of 64 columns
constexpr uint32_t kWords = F == 23u ? 256u : F == 21u ? 1024u : 512u, kRawN = F == 23u ? 4u : 3u;           // table; words a lane for 32 columns
constexpr uint32_t kT = 4u, kFirst = 2u;                            // terms of 16 columns a quarter of a block; a wave's loop runs over quarters
static_assert(kHead + 4u * kQuarter == kTile && kWords / 4u <= kDownRtThreads);
template <class T> using Late = const volatile T __attribute__((address_space(4)))*;
__device__ __forceinline__ uint32_t uni(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
constexpr uint32_t f16_of(int v) {
    if (v == 0) return 0u;
    const uint32_t s = v < 0 ? 0x8000u : 0u;
    uint32_t m = v < 0 ? uint32_t(-v) : uint32_t(v), e = 0u;
    while ((m >> e) > 1u) ++e;
    return s | (e + 15u) << 10 | ((m << (10u - e)) & 0x3ffu);
}
struct Tab { uint32_t w[kWords]; };
constexpr Tab make_tab() {
    namespace t = vegajet::ggml_tables;
    Tab r{};
    if constexpr (F == 23u) for (uint32_t i = 0; i < 256u; ++i) r.w[i] = f16_of(t::kvalues_iq4nl[i & 15u]) | f16_of(t::kvalues_iq4nl[i >> 4]) << 16;
    else for (uint32_t i = 0; i < kWords / 2u; ++i) {
        const uint32_t g = F == 21u ? t::iq3s_grid[i] : t::iq3xxs_grid[i];
        r.w[2u * i] = f16_of(int(g & 255u)) | f16_of(int((g >> 8) & 255u)) << 16;
        r.w[2u * i + 1u] = f16_of(int((g >> 16) & 255u)) | f16_of(int(g >> 24)) << 16;
    }
    return r;
}
alignas(16) __constant__ constexpr Tab kTab = make_tab();
// Weights: one scalar base a quarter, the lane as offset, the rest in the instruction.
template <class T> __device__ __forceinline__ T ldw(uint64_t base, uint32_t v, uint32_t imm) { return *reinterpret_cast<G<const T>>(base + v + imm); }
// The activations of four steps live in s36..s99, outside the compiler's view: as values they left it 36 scalar registers in pieces and it spilled whole loads.
// It may use none of them itself (amdgpu_num_sgpr below; tools: every use of s36.. outside these three forms is a build error). lgkmcnt(0) stands before the first use.
#define VJ_RT_X0 36
template <uint32_t T> __device__ __forceinline__ void xload(uint64_t x, uint32_t o) { asm volatile("s_load_dwordx16 s[%c2:%c3], %0, %1" :: "s"(x), "s"(o), "i"(VJ_RT_X0 + 16 * T), "i"(VJ_RT_X0 + 16 * T + 15)); }
__device__ __forceinline__ void xwait() { asm volatile("s_waitcnt lgkmcnt(0)"); }
template <uint32_t T> __device__ __forceinline__ void dots(const uint32_t (&w)[8], float& h, float& l) {        // 16 products with the leading, 16 with the trailing halves
#define D2(n, a, b) "v_dot2_f32_f16 %0, %" #n ", s%c" #a ", %0\n\tv_dot2_f32_f16 %1, %" #n ", s%c" #b ", %1\n\t"
    constexpr uint32_t b = VJ_RT_X0 + 16u * T;
    asm volatile("v_dot2_f32_f16 %0, %2, s%c6, 0\n\tv_dot2_f32_f16 %1, %2, s%c10, 0\n\t" D2(3, 7, 11) D2(4, 8, 12) D2(5, 9, 13)
        : "=&v"(h), "=&v"(l) : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]), "i"(b), "i"(b + 1u), "i"(b + 2u), "i"(b + 3u), "i"(b + 8u), "i"(b + 9u), "i"(b + 10u), "i"(b + 11u));
    asm volatile(D2(2, 6, 10) D2(3, 7, 11) D2(4, 8, 12) D2(5, 9, 13)
        : "+&v"(h), "+&v"(l) : "v"(w[4]), "v"(w[5]), "v"(w[6]), "v"(w[7]), "i"(b + 4u), "i"(b + 5u), "i"(b + 6u), "i"(b + 7u), "i"(b + 12u), "i"(b + 13u), "i"(b + 14u), "i"(b + 15u));
#undef D2
}
struct Task { uint32_t p, pos, rest; uint64_t at; };                // rest: tile * 2 + block; at: address of these weights
struct Flow { uint32_t raw[kT / 2u][kRawN], dw, hi, hi2, sc; uint32_t d[kFirst][8]; };     // of the next quarter: asked for, not yet waited for
__device__ __forceinline__ void ask_head(Flow& f, uint64_t at, uint32_t lane) {
    f.dw = ldw<uint16_t>(at, lane * 2u, 0u), f.hi = f.hi2 = f.sc = 0u;
    if constexpr (F == 23u) f.hi = ldw<uint16_t>(at, lane * 2u, 128u), f.sc = ldw<uint32_t>(at, lane * 4u, 256u);           // high and low bits of the scales
    if constexpr (F == 21u) f.sc = ldw<uint32_t>(at, lane * 4u, 128u), f.hi = ldw<uint32_t>(at, lane * 4u, 384u), f.hi2 = ldw<uint32_t>(at, lane * 4u, 640u);     // ninth bits of the indices, 128 columns a word
}
// Words of term c. IQ4_XS: two a term. IQ3: indices of the even and of the odd term, then the signs of both (IQ3_XXS: and the scale).
__device__ __forceinline__ void ask_raw(uint32_t (&r)[kT / 2u][kRawN], uint64_t at, uint32_t lane, uint32_t c) {
    const uint32_t g = c >> 1, odd = c & 1u, o = g * kRawN * 256u, v = lane * 4u;
    if constexpr (F == 23u) r[g][2u * odd] = ldw<uint32_t>(at, v, o + odd * 512u), r[g][2u * odd + 1u] = ldw<uint32_t>(at, v, o + odd * 512u + 256u);
    else if (odd) r[g][1] = ldw<uint32_t>(at, v, o + 256u);
    else r[g][0] = ldw<uint32_t>(at, v, o), r[g][2] = ldw<uint32_t>(at, v, o + 512u);
}
// Table reads of a term: 16 weights as 8 pairs of FP16, IQ3 still without their signs.
__device__ __forceinline__ void decode(const uint32_t (&raw)[kT / 2u][kRawN], uint32_t c, uint32_t ninth, Lds tab, uint32_t (&t)[8]) {
    const uint32_t g = c >> 1, odd = c & 1u, two = 2u, three = 3u;
    if constexpr (F == 23u) {
UNR     for (uint32_t i = 0; i < 2u; ++i) {
            const uint32_t q = raw[g][2u * odd + i];
            t[4u * i] = lds_at<uint32_t>(tab, byte_shl<0>(q, two)), t[4u * i + 1u] = lds_at<uint32_t>(tab, byte_shl<1>(q, two));
            t[4u * i + 2u] = lds_at<uint32_t>(tab, byte_shl<2>(q, two)), t[4u * i + 3u] = lds_at<uint32_t>(tab, byte_shl<3>(q, two));
        }
    } else {
        const uint32_t q = raw[g][odd];
        uint32_t o[4] = {byte_shl<0>(q, three), byte_shl<1>(q, three), byte_shl<2>(q, three), byte_shl<3>(q, three)};
        if constexpr (F == 21u) {
            const uint32_t at = 8u * g + 4u * odd;                          // first of the four ninth bits
UNR         for (uint32_t i = 0; i < 4u; ++i) o[i] |= (at + i <= 11u ? ninth << (11u - at - i) : ninth >> (at + i - 11u)) & 0x800u;
        }
UNR     for (uint32_t i = 0; i < 4u; ++i) { const uint64_t v = lds_at<uint64_t>(tab, o[i]); t[2u * i] = uint32_t(v), t[2u * i + 1u] = uint32_t(v >> 32); }
    }
}
__device__ __forceinline__ uint32_t bfi(uint32_t m, uint32_t a, uint32_t b) { uint32_t o; asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(o) : "s"(m), "v"(a), "v"(b)); return o; }
__device__ __forceinline__ uint32_t signs7(uint32_t s) {                    // seven signs and their parity, lane pairs 6, 4, 2, 0 to the left: bits 15 and 31
    uint32_t p, h, m;
    asm("v_bcnt_u32_b32 %0, %1, 0" : "=v"(p) : "v"(s));
    asm("v_lshlrev_b32 %0, 24, %1" : "=v"(h) : "v"(s));
    asm("v_lshl_or_b32 %0, %1, 31, %2" : "=v"(h) : "v"(p), "v"(h));
    asm("v_lshl_or_b32 %0, %1, 9, %2" : "=v"(m) : "v"(s), "v"(h));
    return m;
}
__device__ __forceinline__ void put_signs(uint32_t (&t)[8], uint32_t w, uint32_t odd) {
    if constexpr (F != 23u) {
        const uint32_t a = F == 21u ? (odd ? w << 8 : w) : signs7((odd ? w >> 14 : w) & 127u), b = F == 21u ? a << 4 : signs7((odd ? w >> 21 : w >> 7) & 127u);
UNR     for (uint32_t k = 0; k < 8u; ++k) t[k] = bfi(0x7fff7fffu, t[k], (k < 4u ? a : b) << (F == 21u ? k & 3u : 6u - 2u * (k & 3u)));
    }
}
template <uint32_t N> struct Num { static constexpr uint32_t value = N; };
template <uint32_t N, uint32_t I = 0, class F> __device__ __forceinline__ void each(const F& f) { if constexpr (I < N) { f(Num<I>{}); each<N, I + 1u>(f); } }     // constants from the start: arrays never reach memory
// The next quarter: offset of its weights, and of the activations of its steps 0 and 1. Kept as offsets: scalar registers are for the activations.
struct Then { uint64_t at; uint32_t x0, x1; };
__device__ __forceinline__ Then then_of(uint32_t p, uint32_t pos, uint32_t col, uint64_t at) {
    const uint32_t a = (pos & 63u) * 2048u + col * 64u;
    return {at, a, p == 1u ? a + 64u : ((pos >> 8) & 63u) * 2048u + col * 64u};
}
__device__ __forceinline__ uint32_t xoff(uint32_t pos, uint32_t j, uint32_t col) { asm volatile("" : "+s"(pos)); return ((pos >> (8u * j)) & 63u) * 2048u + col * 64u; }
template <uint32_t P> __device__ __forceinline__ void first_decode(Flow& f, uint32_t ninth, Lds tab) {
    decode(f.raw, 0u, ninth, tab, f.d[0]);
    if (P == 1u) decode(f.raw, 1u, ninth, tab, f.d[1]);
}
// What belongs to one quarter of a block; hi: IQ4_XS high bits of the scales, IQ3_S ninth bits of the indices.
struct Scales { uint32_t sc, hi; float fac; };
__device__ __forceinline__ uint32_t hi_of(uint32_t hi, uint32_t hi2, uint32_t h) { return F == 23u ? hi >> (4u * h) : F == 21u ? (h < 2u ? hi : hi2) >> (16u * (h & 1u)) : 0u; }
// A step is one served row of one term (16 columns). Two steps at a time: one wait, then everything the next two steps need is asked for, then the products.
template <uint32_t P> __device__ __forceinline__ void work(Flow& f, uint32_t pos, uint32_t col, const Then& n, uint32_t lane, uint64_t x, const Scales& q, uint32_t hi_n, uint32_t bo0, uint32_t bo1, Lds tab, float (&out)[P]) {
    constexpr uint32_t S = kT * P;
    uint32_t raw[kT / 2u][kRawN], d[kT][8];
UNR for (uint32_t g = 0; g < kT / 2u; ++g) UNR for (uint32_t i = 0; i < kRawN; ++i) raw[g][i] = f.raw[g][i];
UNR for (uint32_t c = 0; c < kFirst; ++c) UNR for (uint32_t i = 0; i < 8u; ++i) d[c][i] = f.d[c][i];
    float a[2][P], scale = 0.f;
    each<S / 2u>([&](auto half_s) __attribute__((always_inline)) {
        constexpr uint32_t s = 2u * decltype(half_s)::value, T = s & 2u, N = 2u - T;      // the pair of steps under way and the next one; a quarter has an even number of pairs
        xwait();
UNR     for (uint32_t z = s; z < s + 2u; ++z) if (z % P == 0u) UNR for (uint32_t i = 0; i < 8u; ++i) asm volatile("" : "+v"(d[z / P][i]));
        BAR();
        if constexpr (s + 2u < S) xload<N>(x, xoff(pos, (s + 2u) % P, col + (s + 2u) / P)), xload<N + 1u>(x, xoff(pos, (s + 3u) % P, col + (s + 3u) / P));
        else xload<N>(x, n.x0), xload<N + 1u>(x, n.x1);
UNR     for (uint32_t z = s; z < s + 2u; ++z) if (z % P == 0u) ask_raw(f.raw, n.at, lane, z / P);
UNR     for (uint32_t z = s + 2u; z < s + 4u; ++z) if (z < S && z % P == 0u) decode(raw, z / P, q.hi, tab, d[z / P]);
        if constexpr (s + 2u >= S) first_decode<P>(f, hi_n, tab);
        BAR();
        each<2u>([&](auto half_z) __attribute__((always_inline)) {
            constexpr uint32_t z = s + decltype(half_z)::value, c = z / P, j = z % P, g = c >> 1;
            if constexpr (j == 0u) {
                if constexpr (!(c & 1u)) scale = q.fac * (F == 23u ? static_cast<float>(static_cast<int>(ubfe(q.sc, 4u * g, 4u) | ubfe(q.hi, 2u * g, 2u) << 4) - 32)
                                                        : F == 21u ? static_cast<float>(2u * ubfe(q.sc, 4u * g, 4u) + 1u) : (static_cast<float>(raw[g][2] >> 28) + .5f) * .5f);
                put_signs(d[c], raw[g][2], c & 1u);
            }
            float h, l;
            dots<T + decltype(half_z)::value>(d[c], h, l);
            float v = scale * fmaf(l, 1.f / 1024.f, h);
            uint32_t re = 0x3f800000u - ((((j < 2u ? bo0 : bo1) >> (16u * (j & 1u) + c)) & 1u) << 27);      // 1 or 2^-16
            asm("" : "+s"(re));
            v *= flt(re);
            constexpr uint32_t lv = uint32_t(__builtin_ctz(~c));            // sums that end here: binary counter
UNR         for (uint32_t i = 0; i < 2u; ++i) if (i < lv) v += a[i][j];
            asm volatile("" : "+v"(v));
            if (lv < 2u) a[lv][j] = v; else out[j] = v;
            BAR();
        });
    });
}
}  // namespace

extern "C" __global__ __launch_bounds__(kDownRtThreads, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR), amdgpu_num_sgpr(VJ_RT_X0 + 6))) void VJ_HY_NAME(const DownRowsKA k) {
    __shared__ struct alignas(16) { uint32_t w[kWords]; } m;
    const uint32_t group = uni(blockIdx.x), tid = threadIdx.x, lane = tid & 63u, wave = uni(tid >> 6);
    const uint32_t D = reinterpret_cast<Late<uint32_t>>(k.list)[0] & 255u;
    if (uni((k.abi ^ kDownRtAbi) | uint32_t(k.rows - 1u >= kDrMaxRows) | uint32_t(D - 1u >= kDrMaxExperts) | uint32_t(group >= kG)) != 0u) return;
    asm volatile("" ::: "s99");                                      // the size of the register file the wave gets counts this one
    if (wave < (kWords + 255u) / 256u) reinterpret_cast<WideQ*>(m.w)[tid] = gp<const WideQ>(reinterpret_cast<uint64_t>(kTab.w))[tid];
    const auto args = [] { return (Late<DownRowsKA>)__builtin_amdgcn_kernarg_segment_ptr(); };     // read where they are used: scalar registers are for the activations
    const auto task = [&](uint32_t i) {
        asm volatile("" : "+s"(i));                                  // hidden, else the compiler keeps the block's number over the whole loop
        const auto l = reinterpret_cast<Late<uint32_t>>(args()->list);
        const uint32_t counts = l[0];
        if (i >= (counts & 255u) * 48u) return Task{0u, 0u, 0u, 0ull};
        const uint32_t e = ((i >> 4) * 171u) >> 9, rest = i - e * 48u, id = l[2u + 2u * e] & 511u, pos = l[3u + 2u * e] & 0x3f3f3f3fu;
        return Task{e < (counts >> 24) ? 4u : e < ((counts >> 16) & 255u) ? 3u : e < ((counts >> 8) & 255u) ? 2u : 1u, pos, rest,
                    args()->w + uint64_t(id) * args()->stride + ((rest & 1u) * 24u + (rest >> 1)) * kTile};
    };
    const auto place = [](uint32_t i) { asm volatile("" : "+s"(i)); return i - (((i >> 4) * 171u) >> 9) * 48u; };     // tile * 2 + block, made again where it is used
    uint32_t at_task = uni(wave * kG + group);
    Flow f{};
    uint32_t P0, pos; uint64_t at;                                   // the task under way
    { const Task t = task(at_task); P0 = t.p, pos = t.pos, at = t.at; }
    { const Then t = then_of(P0, pos, (place(at_task) & 1u) * 16u, at + kHead); xload<0>(k.x, t.x0), xload<1>(k.x, t.x1); }     // also without a task (row 0): so no path reads what was never loaded
    if (P0 != 0u) {
        ask_head(f, at, lane);
UNR     for (uint32_t c = 0; c < kT; ++c) ask_raw(f.raw, at + kHead, lane, c);
    }
    __syncthreads();
    const Lds tab = lds_ptr(m.w);
    const auto run = [&](auto& s) {
        constexpr uint32_t P = sizeof(s) / sizeof(float);
        if (P0 == P) first_decode<P>(f, f.hi, tab);
#pragma nounroll
        while (P0 == P) {
            const uint32_t hi = f.hi, hi2 = f.hi2, sc = f.sc, blk = place(at_task) & 1u;
            const float fac = half(f.dw);
            uint32_t bo[4] = {};
            { const uint64_t boost = args()->boost;
UNR           for (uint32_t j = 0; j < P; ++j) bo[j] = (*reinterpret_cast<Late<uint32_t>>(boost + ((pos >> (8u * j)) & 63u) * 4u) >> (blk * 16u)) & 0xffffu; }
            uint32_t bo0 = bo[0] | bo[1] << 16, bo1 = bo[2] | bo[3] << 16;
            float q[P], a2[P];
#pragma nounroll
            for (uint32_t h = 0; h < 4u; ++h) {
                uint32_t hid = h, base = place(at_task) & 1u;               // hidden: made here in every turn, nothing of it is kept in scalar registers over the loop
                asm volatile("" : "+s"(hid), "+s"(base));
                const uint32_t col = base * 16u + 4u * hid;
                at += hid == 0u ? kHead + kQuarter : kQuarter;              // weights of the next quarter; behind the last one it is not used
                Then n = then_of(P, pos, col + 4u, at);
                uint32_t ln = lane, hi_n = hi_of(hi, hi2, hid + 1u);
                if (h == 3u) {
                    Task t = task(at_task + kAll);
                    if (t.p == 0u) t = Task{P, pos, base, at - 2u * kQuarter}, ln = 0u;     // nothing follows: all lanes read one place
                    n = then_of(t.p, t.pos, (t.rest & 1u) * 16u, t.at + kHead);
                    ask_head(f, t.at, ln);
                    hi_n = f.hi;
                }
                work<P>(f, pos, col, n, ln, k.x, Scales{sc >> (8u * hid), hi_of(hi, hi2, hid), fac}, hi_n, bo0, bo1, tab, q);
                if ((h & 1u) == 0u) { UNR for (uint32_t j = 0; j < P; ++j) a2[j] = q[j]; }
                else { UNR for (uint32_t j = 0; j < P; ++j) q[j] += a2[j]; if (h == 3u) UNR for (uint32_t j = 0; j < P; ++j) q[j] += s[j]; UNR for (uint32_t j = 0; j < P; ++j) s[j] = q[j]; }
                bo0 >>= 4u, bo1 >>= 4u;
            }
            const uint64_t part = args()->part;
            const uint32_t rest = place(at_task), tile = rest >> 1;
UNR         for (uint32_t j = 0; j < P; ++j) gp<float>(part)[((tile * 64u + ((pos >> (8u * j)) & 63u)) * 2u + (rest & 1u)) * 64u + lane] = s[j];
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            uint32_t last = 0u, first_lane = lane;
            asm volatile("" : "+v"(first_lane));                    // its mask is made here, not kept over the products
            if (first_lane == 0u) {
                const auto c = gp<uint32_t>(args()->done) + tile * 16u;
                if (__hip_atomic_fetch_add((uint32_t*)c, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == (*reinterpret_cast<Late<uint32_t>>(args()->list) & 255u) * 2u - 1u) { *c = 0u; last = 1u; }
            }
            if (uni(last) != 0u) {
                const uint32_t rows = args()->rows, step = args()->y_step;
#pragma nounroll
                for (uint32_t r = 0; r < rows; ++r) {
                    const auto b = gp<const float>(part) + (tile * 64u + r * 16u) * 128u + lane;
                    float y[2][16], z[8];
UNR                 for (uint32_t i = 0; i < 32u; ++i) y[i >> 4][i & 15u] = b[i * 64u];
UNR                 for (uint32_t i = 0; i < 8u; ++i) { const float* v = &y[i >> 2][(i & 3u) * 4u]; z[i] = ((v[0] + v[1]) + v[2]) + v[3]; }
                    gp<float>(args()->out)[r * step + tile * 64u + lane] = ((z[7] + z[6]) + (z[5] + z[4])) + ((z[3] + z[2]) + (z[1] + z[0]));
                }
            }
            { at_task += kAll; const Task n = task(at_task); P0 = n.p, pos = n.pos, at = n.at; }
            asm volatile("" : "+s"(P0));
        }
    };
    { float s[4]; run(s); } { float s[3]; run(s); } { float s[2]; run(s); } { float s[1]; run(s); }
    xwait();
}
