// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash: exact FP32 x Q8 products for one row with stationary activations (gfx906).
// A lane keeps 16 activations for the whole launch and walks down the rows; 16 lanes are a block of 256 weights, a workgroup
// is one unit of up to VJ_HY_NB blocks. Up to four matrices ("segments") run in one launch. Layout: vj_hy41_q8_abi.hpp.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "ops/kernels/hy41/vj_hy41_q8_abi.hpp"

#ifndef VJ_HY_NB
#define VJ_HY_NB 12  // blocks per workgroup: 12 = 3 waves, 24 = 6 waves
#endif
#ifndef VJ_HY_VGPR
#define VJ_HY_VGPR 40
#endif
#ifndef VJ_HY_AHEAD
#define VJ_HY_AHEAD 1  // rows in flight beyond the one being computed
#endif
#ifndef VJ_HY_BURST
#define VJ_HY_BURST 1  // all arguments in one load
#endif
#ifndef VJ_HY_WIDE
#define VJ_HY_WIDE 1  // BF16, F32: steps in flight beyond the one being computed
#endif
#ifndef VJ_HY_FMTS
#define VJ_HY_FMTS 1  // bit f: segments of format f are possible (1 Q8, 2 BF16, 4 F32)
#endif
#ifndef VJ_HY_NAME
#define VJ_HY_NAME vj_hy41_q8_row1_nb12
#endif
#ifndef VJ_HY_ARGS  // a file that includes this one may add arguments and work after the products (vj_hy41_ffn_in.hip, lane ffn)
#define VJ_HY_ARGS Q8Args
#define VJ_HY_TAIL(args, segment, thread, lds)
#endif
#ifndef VJ_HY_GROUP  // several token rows in one launch: which group of the one-row launch this is, and what moves its vectors to its own row
#define VJ_HY_GROUP blockIdx.x
#define VJ_HY_MOVE(args, seg, si)
#endif
#ifndef VJ_HY_CELLS
#define VJ_HY_CELLS 0  // 1: a unit is the three rows c, c + 1024, c + 2048 of a cell (Q8, 3072 rows); the tail makes the outputs (vj_hy41_ffn_out.hip)
#endif
#ifndef VJ_HY_LDS_MORE
#define VJ_HY_LDS_MORE 0  // floats behind the partial sums, for the tail
#endif

using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;
namespace {
struct Row {
    uint4 q;
    uint16_t s;
};

__device__ __forceinline__ Row fetch(G<const uint8_t> w, uint32_t qo, uint32_t so) {
    Row r;
    __builtin_memcpy(&r.q, w + qo, 16);
    __builtin_memcpy(&r.s, w + so, 2);
    return r;
}
__device__ __forceinline__ float eval(const Row& r, const float* x) {
#ifdef VJ_HY_READONLY
    return flt(r.q.x ^ r.q.y ^ r.q.z ^ r.q.w ^ r.s);
#else
    float d = dot4(r.q.x, x, 0.f);
    d = dot4(r.q.y, x + 4, d);
    d = dot4(r.q.z, x + 8, d);
    d = dot4(r.q.w, x + 12, d);
    return d * half(r.s);
#endif
}
// One step of an F32 or BF16 row: the weights at activations x[0..3] or x[0..7].
template <uint32_t F> struct FmtTag { static constexpr uint32_t value = F; };
template <uint32_t FMT> __device__ __forceinline__ float eval_wide(const uint4& q, const float* x, float d) {
#ifdef VJ_HY_READONLY
    return d + flt(q.x ^ q.y ^ q.z ^ q.w);
#else
    const uint32_t v[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        if constexpr (FMT == kFmtF32) {
            d = fmaf(flt(v[i]), x[i], d);
        } else {
            d = fmaf(flt(v[i] << 16), x[2u * i], d);
            d = fmaf(flt(v[i] & 0xffff0000u), x[2u * i + 1u], d);
        }
    }
    return d;
#endif
}
}  // namespace

extern "C" __global__ __launch_bounds__(VJ_HY_NB * 16, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR)))
void VJ_HY_NAME(VJ_HY_ARGS a) {
#if VJ_HY_BURST
    const Q8Args k = args_burst<Q8Args>(a);
#else
    const Q8Args& k = a;
#endif
    if (k.abi != kQ8Abi) return;
    __shared__ float part[kQ8PartFloats + VJ_HY_LDS_MORE];
#ifdef VJ_HY_HEAD
    VJ_HY_HEAD(a);
#endif
#ifdef VJ_HY_PREFOLD_PRODUCT
    constexpr unsigned threads=VJ_HY_NB*16, prefix=(kPrefoldRows+threads-1)/threads;
    if(blockIdx.x<prefix){prefold_one(a,blockIdx.x*threads+threadIdx.x); return;}
    const uint32_t g=blockIdx.x-prefix;
#elif defined(VJ_HY_ROUTER_FIRST) && VJ_HY_ROUTER_FIRST
    // Whole FFN input only. Make router groups eligible first, without changing
    // the segment ABI or the order of a single sum. Selection never spins.
    const uint32_t g = q8_router_first(blockIdx.x, k);
#else
    const uint32_t g = VJ_HY_GROUP;
#endif
    uint32_t si = 0u, wg0 = 0u;
#if VJ_HY_BURST
    Q8Seg s = k.s[0];  // from registers: no index into memory
#pragma unroll
    for (uint32_t i = 1u; i < 4u; ++i)
        if (i < k.nseg && g >= k.s[i - 1u].wg_end) {
            si = i;
            wg0 = k.s[i - 1u].wg_end;
            s = k.s[i];
        }
#else
    while (si + 1u < k.nseg && g >= k.s[si].wg_end) ++si;
    const Q8Seg s = k.s[si];
    wg0 = si ? k.s[si - 1u].wg_end : 0u;
#endif
    VJ_HY_MOVE(a, s, si);
    const uint32_t nb = s.shape & 255u, sub = (s.shape >> 8) & 255u, mode = (s.shape >> 16) & 255u, fmt = s.shape >> 24;
#ifdef VJ_HY_DEAL
    // Rows dealt out in turn: group g of G takes rows g, g + G, g + 2G .. instead of a block. Same rows a group, same sums. Neighbouring groups
    // then start on different 4 KB pages and stay apart; blocks of 1.5 page rows (BF16) all sit on the same few memory channels. sub = 1 only.
    const uint32_t deal = s.wg_end - wg0, pair = mode == kQ8SwiGlu ? 1u : 0u;
    const Q8Span u = {(g - wg0) << pair, (s.q + (g - wg0 < s.rem ? 1u : 0u)) << pair};
#else
    const Q8Span u = q8_units(g - wg0, s.q, s.rem, mode);
#endif
    const uint32_t tid = threadIdx.x, blk = tid >> 4, l = tid & 15u;
    const uint32_t cb = sub == 1u ? nb : sub == 2u ? nb >> 1 : nb / 3u;
#ifdef VJ_HY_WHOLE_GROUP  // all lanes have a block: the group leaves together or not at all, no barrier behind a condition of single lanes
    uint32_t leave = (nb ^ uint32_t(VJ_HY_NB)) | uint32_t(u.n == 0u) | ((((VJ_HY_FMTS & 7u) >> (fmt & 31u)) & 1u) ^ 1u);
#ifndef HY41_EMU
    leave = __builtin_amdgcn_readfirstlane(leave);
#endif
    if (leave) return;
#else
    if (blk >= nb || u.n == 0u || fmt > 2u || !((VJ_HY_FMTS >> fmt) & 1u)) return;
#endif

    const uint32_t ub = dense_unit_bytes(nb, fmt);
    const auto w = gp<const uint8_t>(s.w + static_cast<uint64_t>(u.first) * ub);
    float x[16];
    if constexpr (VJ_HY_FMTS == 1) {
        __builtin_memcpy(x, gp<const float>(s.x) + q8_x_index(blk, cb, sub, l), 64);
    } else {  // other formats: a lane's activations lie in up to four pieces
        const auto xb = gp<const float>(s.x) + (q8_x_index(blk, cb, sub, l) - l * 16u);
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) __builtin_memcpy(x + c * 4u, xb + dense_x_chunk(l, c, fmt), 16);
    }

    uint32_t slot = blk;
    const auto put = [&](float v) {  // partial sums of unit i lie at (i + 1) * nb; row 0 takes the empty first call
        if (l == 15u) part[slot] = v;
        slot += nb;
    };
    const auto run_q8 = [&] {
        // Fetches after the last row repeat the last row (cache hits): no branch around a load, so no full wait in the loop.
        constexpr uint32_t D = VJ_HY_AHEAD + 1u;
        uint32_t qo = q8_off(blk, l), so = q8_scale_off(nb, blk, l);
#if VJ_HY_CELLS
        uint32_t left = u.n * 3u - 1u, todo = u.n * 3u, third = 0u;
        const auto step = [&] {
            const uint32_t st = left ? (third == 2u ? ub - 2048u * ub : 1024u * ub) : 0u;  // offsets modulo 2^32, always inside the matrix
            third = third == 2u ? 0u : third + 1u;
#else
        uint32_t left = u.n - 1u, todo = u.n;
        const auto step = [&] {
#ifdef VJ_HY_DEAL
            const uint32_t hop = pair ? (left & 1u ? 1u : 2u * deal - 1u) : deal;      // gate r, up r, gate r + G: an odd number is left after a gate
            const uint32_t st = left ? hop * ub : 0u;
#else
            const uint32_t st = left ? ub : 0u;
#endif
#endif
            left -= left ? 1u : 0u;
            qo += st;
            so += st;
        };
        Row r[D];
#pragma unroll
        for (uint32_t p = 0u; p + 1u < D; ++p) {
            r[p] = fetch(w, qo, so);
            step();
        }
        __builtin_amdgcn_sched_barrier(0);
        float prev = 0.f;
#pragma nounroll
        for (;;) {
            bool done = false;
#pragma unroll
            for (uint32_t p = 0u; p < D; ++p) {
                r[(p + D - 1u) % D] = fetch(w, qo, so);
                step();
                __builtin_amdgcn_sched_barrier(0);
                const float v = eval(r[p], x);
                put(sum16(prev));
                prev = v;
                if (--todo == 0u) {
                    done = true;
                    break;
                }
            }
            if (done) break;
        }
        put(sum16(prev));

    };
    // F32 and BF16: S steps of 16 bytes per row, VJ_HY_WIDE steps in flight beyond the one being computed; after the last row it repeats.
    const auto run_wide = [&] __device__ (auto tag) {
        constexpr uint32_t FMT = decltype(tag)::value;
        constexpr uint32_t S = FMT == kFmtBf16 ? 2u : 4u, X = FMT == kFmtBf16 ? 8u : 4u, A = VJ_HY_WIDE, R = 4u;
        static_assert(A < R && A <= S);
        uint32_t qo = dense_off(blk, l, 0u, FMT), left = u.n - 1u;
        const auto get = [&] __device__ (uint32_t o) {
            const WideQ q = *reinterpret_cast<G<const WideQ>>(w + qo + o);  // __builtin_memcpy is a host function inside a template
            uint4 o4;
            o4.x = q.x, o4.y = q.y, o4.z = q.z, o4.w = q.w;
            return o4;
        };
        uint4 r[R];
#pragma unroll
        for (uint32_t p = 0u; p < A; ++p) {
            r[p % R] = get(p * 256u);
        }
        __builtin_amdgcn_sched_barrier(0);
        float prev = 0.f;
#pragma nounroll
        for (uint32_t todo = u.n; todo != 0u; --todo) {
            uint4 now[S + A];
#pragma unroll
            for (uint32_t p = 0u; p < A; ++p) now[p] = r[p];
            float v = 0.f;
#pragma unroll
            for (uint32_t p = 0u; p < S; ++p) {
                const uint32_t f = (p + A) % S;  // step to ask for
                if (f == 0u) {
#ifdef VJ_HY_DEAL
                    qo += left ? deal * ub : 0u;
#else
                    qo += left ? ub : 0u;
#endif
                    left -= left ? 1u : 0u;
                }
                now[p + A] = get(f * 256u);
                __builtin_amdgcn_sched_barrier(0);
                v = eval_wide<FMT>(now[p], x + p * X, v);
            }
#pragma unroll
            for (uint32_t p = 0u; p < A; ++p) r[p] = now[S + p];
            put(sum16(prev));
            prev = v;
        }
        put(sum16(prev));
    };
    if ((VJ_HY_FMTS & 1u) && fmt == kFmtQ8) run_q8();
    if constexpr ((VJ_HY_FMTS & 2u) != 0u)
        if (fmt == kFmtBf16) run_wide(FmtTag<kFmtBf16>{});
    if constexpr ((VJ_HY_FMTS & 4u) != 0u)
        if (fmt == kFmtF32) run_wide(FmtTag<kFmtF32>{});

    __syncthreads();
#if !VJ_HY_CELLS
    const uint32_t outs = mode == kQ8SwiGlu ? u.n >> 1 : u.n * sub;
    const uint32_t row0 = mode == kQ8SwiGlu ? u.first >> 1 : u.first * sub;
#ifdef VJ_HY_DEAL
    const uint32_t row = row0 + tid * deal;
    if (tid < outs && row < s.rows) {
        const auto y = gp<float>(s.y) + row;
#else
    if (tid < outs && row0 + tid < s.rows) {
        const auto y = gp<float>(s.y) + (row0 + tid);
#endif
        float v = 0.f;
        if (mode == kQ8SwiGlu) {
            float up = 0.f;
            const uint32_t b0 = tid * 2u * nb + nb;
            for (uint32_t b = 0u; b < nb; ++b) {
                v += part[b0 + b];
                up += part[b0 + nb + b];
            }
            v = v / (1.f + expf1(-v)) * up;
        } else {
            const uint32_t b0 = tid * cb + nb;
            for (uint32_t b = 0u; b < cb; ++b) v += part[b0 + b];
            if (mode == kQ8Add) v += *y;
            if (mode == kQ8Sigmoid) v = 1.f / (1.f + expf1(-v));
        }
        *y = v;
    }
#endif
    VJ_HY_TAIL(a, si, tid, part);
}
