// SPDX-License-Identifier: AGPL-3.0-only
// Rung 1 silicon falsification probe: Q2 2.25-bpw routed GEMV streamer (VJ_Q2G64,
// see vj_ds41_q2.hpp). Standalone bench object only; no inference dispatch binds it.
//
// Lane == row. Every wave owns one 64-row x 5120 block per batch and streams it with
// one global_load_dwordx4 (nontemporal) per lane per 64-weight group, double-buffered
// (D = 2: the next group's codes are in flight while the current group decodes), plus
// one dwordx4 of eight FP16 scales per lane every eight groups (also one ahead).
// Activations and group sums are wave-uniform scalar loads (constant cache -> SGPR),
// so the decode is 5 VALU + 4 v_dot4_i32_i8 per 16 weights plus a 4-op group epilogue
// (~0.67 lane-ops / weight vs ~2.5 for T3), and no cross-lane reduction is needed.
//
// vj_ds41_q2_stream_only is the control: identical loads and loop, the decode replaced
// by an XOR fold, which measures the streaming skeleton's own HBM ceiling.
#include <hip/hip_runtime.h>
#include <type_traits>
#include "vj_ds41_q2.hpp"

namespace {
using namespace vjq2;
template<class T> using Global = T __attribute__((address_space(1)))*;
template<class T> using Const = const T __attribute__((address_space(4)))*;
template<class T> __device__ __forceinline__ Global<T> gptr(uint64_t a) { return reinterpret_cast<Global<T>>(a); }

using V4 = U __attribute__((ext_vector_type(4)));
__device__ __forceinline__ V4 load(Global<const V4> p) { return __builtin_nontemporal_load(p); }

__device__ __forceinline__ int group_dot(V4 c, Const<U> x, int nx3) {
    int a1 = 0, a4 = 0, a16 = 0;
    const U w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (U i = 0; i < 4; ++i) {
        const U q = w[i];
        a1 = __builtin_amdgcn_sdot4(int(q & 0x03030303u), int(x[4 * i + 0]), a1, false);
        a4 = __builtin_amdgcn_sdot4(int(q & 0x0c0c0c0cu), int(x[4 * i + 1]), a4, false);
        a16 = __builtin_amdgcn_sdot4(int(q & 0x30303030u), int(x[4 * i + 2]), a16, false);
        a16 = __builtin_amdgcn_sdot4(int((q >> 2) & 0x30303030u), int(x[4 * i + 3]), a16, false);
    }
    return 2 * a1 + (a4 >> 1) + (a16 >> 3) + nx3;
}

__device__ __forceinline__ float half_of(V4 s, U i) {
    const U word = i < 2 ? s.x : i < 4 ? s.y : i < 6 ? s.z : s.w;
    return float(__builtin_bit_cast(_Float16, uint16_t(word >> (16 * (i & 1)))));
}

template<bool Decode>
__device__ __forceinline__ void stream(const Stream& a) {
    const U tid = threadIdx.x, lane = tid & 63;
    const U wave = blockIdx.x * waves_per_wg + __builtin_amdgcn_readfirstlane(tid >> 6);
    const auto act = reinterpret_cast<Const<U>>(a.act);
    const auto nx3 = reinterpret_cast<Const<int>>(a.act + k);
    auto times = gptr<unsigned long long>(a.times) + 2 * blockIdx.x;
    if (!tid) times[0] = __builtin_amdgcn_s_memrealtime();
    // Byte offsets stay in VGPRs (saddr + voffset loads). Each offset is re-tied
    // to the previous group's result through an empty asm, so LLVM cannot hoist
    // group g+2's load above group g's math: D = 2 exactly (one tile in flight
    // while one decodes). The pipeline never drains between blocks: the last
    // group of block b prefetches group 0 (and scale pack 0) of block b+1. The
    // final block prefetches block 0 again (harmless, < 0.1% extra traffic).
    const uint64_t first = a.weights + uint64_t(wave) * block_bytes;
    const uint64_t step = uint64_t(waves) * block_bytes;
    uint64_t base = first;
    V4 c_next = load(gptr<const V4>(base + lane * 16));
    V4 s_a = load(gptr<const V4>(base + codes_bytes + lane * 16)), s_b{};
#pragma nounroll
    for (U b = 0; b < a.batches; ++b) {
        const uint64_t next = b + 1 < a.batches ? base + step : first;
        U vo = lane * 16, vs = codes_bytes + lane * 16;
        float acc = 0.f;
        U fold = 0;
        // One scale pack (eight groups). The next pack is fetched into the register
        // set that is not being read; packs ping-pong, so no register copy (and no
        // vmcnt(0) drain) sits on a loop back-edge.
        auto pack = [&](auto last, U p, const V4& s_use, V4& s_fill) {
            vs += lanes * 16;
            s_fill = load(gptr<const V4>(last.value ? next + codes_bytes + lane * 16 : base + vs));
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (U i = 0; i < scale_pack; ++i) {
                const U g = p * scale_pack + i;
                const V4 c = c_next;
                vo += lanes * 16;
                c_next = load(gptr<const V4>(last.value && i + 1 == scale_pack ? next + lane * 16 : base + vo));
                // Issue the next tile before waiting on the current one (vmcnt(1), never 0).
                __builtin_amdgcn_sched_barrier(0);
                if constexpr (Decode) {
                    const int t = group_dot(c, act + g * 16, nx3[g]);
                    acc = __builtin_fmaf(half_of(s_use, i), float(t), acc);
                    asm volatile("" : "+v"(vo) : "v"(acc));
                } else {
                    fold ^= c.x ^ c.y ^ c.z ^ c.w;
                    asm volatile("" : "+v"(vo) : "v"(fold));
                }
            }
            if constexpr (!Decode) fold ^= s_use.x ^ s_use.y ^ s_use.z ^ s_use.w;
            asm volatile("" : "+v"(vs) : "v"(vo));
        };
        using Mid = std::integral_constant<bool, false>;
        using End = std::integral_constant<bool, true>;
        static_assert(packs_per_row == 10);
#pragma nounroll
        for (U p = 0; p < 8; p += 2) {
            pack(Mid{}, p, s_a, s_b);
            pack(Mid{}, p + 1, s_b, s_a);
        }
        pack(Mid{}, 8, s_a, s_b);
        pack(End{}, 9, s_b, s_a);
        const uint64_t row = (uint64_t(b) * waves + wave) * lanes + lane;
        if constexpr (Decode) gptr<float>(a.output)[row] = acc * a.act_scale;
        else gptr<U>(a.output)[row] = fold;
        base = next;
    }
    __builtin_amdgcn_s_waitcnt(0);
    __syncthreads();
    if (!tid) times[1] = __builtin_amdgcn_s_memrealtime();
    __builtin_amdgcn_s_waitcnt(0);
}

__device__ __forceinline__ bool admit(const Stream& a) {
    return gridDim.x == wgs && blockDim.x == threads && a.k_dim == k && a.abi == abi_v1 &&
           a.weights && a.act && a.output && a.times && !(a.weights & 15) && !(a.act & 15);
}
} // namespace

extern "C" __global__ __launch_bounds__(256)
void vj_ds41_q2_dp4a_streamer(vjq2::Stream a) {
    if (!admit(a)) { __builtin_amdgcn_s_waitcnt(0); return; }
    stream<true>(a);
}

extern "C" __global__ __launch_bounds__(256)
void vj_ds41_q2_stream_only(vjq2::Stream a) {
    if (!admit(a)) { __builtin_amdgcn_s_waitcnt(0); return; }
    stream<false>(a);
}
