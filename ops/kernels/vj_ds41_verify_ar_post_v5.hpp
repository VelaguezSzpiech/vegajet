// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"

// The CPU replay uses the same lane mapping, wire packing and vector math.
namespace vjds41split::v5 {
using F4 = float __attribute__((vector_size(16)));
using U4 = uint32_t __attribute__((vector_size(16)));
using U2 = uint32_t __attribute__((vector_size(8)));
constexpr uint32_t D = b::kDim, pushes = b::kTile / 8, quads = b::kTile / 4;
static_assert(kArV5MaxM * pushes <= kArV5Threads - 64 && kArV5MaxM * 4 <= 64);

// Offsets are in elements (not packed words), including the rank/bank pitch.
template<uint32_t Width>
VJ_FHD uint32_t element(uint32_t tile, uint32_t task) {
    constexpr uint32_t n = b::kTile / Width;
    return task / n * D + tile * b::kTile + task % n * Width;
}
VJ_FHD uint32_t wire(uint32_t M, uint32_t epoch, uint32_t rank, uint32_t elem) {
    return ((epoch & 1u) * b::kTp + rank) * (M * D) + elem;
}
VJ_FHD uint32_t pair(float lo, float hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    using vegajet::vmar::ar_f32_to_f16;
    return ar_f32_to_f16(lo) | (uint32_t(ar_f32_to_f16(hi)) << 16);
#else
    // vmar's host fallback truncates; emulate __float2half_rn instead.
    return vjf::f2h(lo) | (uint32_t(vjf::f2h(hi)) << 16);
#endif
}
VJ_FHD U4 pack(F4 lo, F4 hi) {
    return U4{pair(lo[0], lo[1]), pair(lo[2], lo[3]), pair(hi[0], hi[1]), pair(hi[2], hi[3])};
}
template<bool PreserveNan>
VJ_FHD float widen(uint16_t h) {
    if (PreserveNan && (h & 0x7fffu) > 0x7c00u)
        return vjf::as_f32(((h & 0x8000u) << 16) | 0x7f800000u | ((h & 0x3ffu) << 13));
#if defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
    return vjf::h2f(h);
#endif
}
template<bool PreserveNan, bool Moe>
VJ_FHD F4 sum_impl(U2 x, U2 y, U2 z) {
    F4 f;
#if defined(__HIPCC__)
    #pragma unroll
#endif
    for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t i = j / 2, shift = 16 * (j & 1u);
        const float a = widen<PreserveNan>(uint16_t(x[i] >> shift));
        const float b1 = widen<PreserveNan>(uint16_t(y[i] >> shift));
        const float c = widen<PreserveNan>(uint16_t(z[i] >> shift));
        // Mega starts at +0; MoE preserves a negative zero from rank 0.
        f[j] = ((Moe ? a : 0.f + a) + b1) + c;
    }
    return f;
}
template<bool PreserveNan>
VJ_FHD F4 sum(U2 x, U2 y, U2 z, bool moe) {
    return moe ? sum_impl<PreserveNan, true>(x, y, z) : sum_impl<PreserveNan, false>(x, y, z);
}
// Set bit 15 in each half iff |h| > 0x7c00; neither addition can carry
// across the pair. Keep twelve divergent NaN fixups off the finite path.
VJ_FHD uint32_t nan_bits(uint32_t w) { return (w & 0x7fff7fffu) + 0x03ff03ffu; }
template<bool Moe>
VJ_FHD F4 reduce_t(U2 x, U2 y, U2 z) {
    if constexpr (!Moe) {
        const uint32_t bits = nan_bits(x[0]) | nan_bits(x[1]) | nan_bits(y[0]) |
                              nan_bits(y[1]) | nan_bits(z[0]) | nan_bits(z[1]);
        if (__builtin_expect((bits & 0x80008000u) != 0u, false))
            return sum_impl<true, false>(x, y, z);
    }
    return sum_impl<false, Moe>(x, y, z);
}
VJ_FHD F4 reduce(U2 x, U2 y, U2 z, bool moe) {
    return moe ? reduce_t<true>(x, y, z) : reduce_t<false>(x, y, z);
}
struct Weights { float c0, c1, c2, c3, p; };
VJ_FHD Weights weights(VJGC<float> comb, VJGC<float> post, uint32_t mk) {
    const auto c = comb + 16 * (mk / 4) + mk % 4;
    return {c[0], c[4], c[8], c[12], post[mk]};
}
template<bool Moe>
VJ_FHD F4 update_t(Weights w, F4 f, F4 q0, F4 q1, F4 q2, F4 q3) {
    F4 out;
#if defined(__HIPCC__)
    #pragma unroll
#endif
    for (uint32_t j = 0; j < 4; ++j) {
        if constexpr (Moe)
            out[j] = post_update_moe(f[j], w.p, w.c0, w.c1, w.c2, w.c3, q0[j], q1[j], q2[j], q3[j]);
        else
            out[j] = post_update(f[j], w.p, w.c0, w.c1, w.c2, w.c3, q0[j], q1[j], q2[j], q3[j]);
    }
    return out;
}
VJ_FHD F4 update(bool moe, Weights w, F4 f, F4 q0, F4 q1, F4 q2, F4 q3) {
    return moe ? update_t<true>(w, f, q0, q1, q2, q3) : update_t<false>(w, f, q0, q1, q2, q3);
}

template<class T>
VJ_FHD T load_nt(VJGC<T> p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(p);
#else
    T v;
    memcpy(&v, p, sizeof v);
    return v;
#endif
}
VJ_FHD bool reject_partial(const ArArgs& a) {
    return a.write_out && load_nt(vjgc<uint32_t>(a.status)) != 0;
}
// SOL DOWN writes seven [M,D] planes. Match combine7's left-to-right FP32
// order before the single FP16 rounding. No other WG consumes plane zero.
template<bool Sched = true>
VJ_FHD F4 combine_quad(VJGC<F4> src, uint32_t pitch) {
    F4 x = load_nt(src);
#if defined(__HIPCC__)
    #pragma unroll
#endif
    for (unsigned j = 1; j < 7; ++j) {
        x += load_nt(src + j * pitch);
#if defined(__HIP_DEVICE_COMPILE__)
        // Four loads in flight per region keeps the legacy double-quad combine
        // at 0 spills.  The quad-mapped AR_OPT path issues one quad per lane and
        // lets the scheduler keep all seven planes overlapping inside 40 VGPRs.
        if constexpr (Sched) if (j == 3) __builtin_amdgcn_sched_barrier(0);
#endif
    }
    return x;
}
template<bool Combine = false>
VJ_FHD void push(const ArArgs& a, uint32_t tile, uint32_t tid) {
    const uint32_t elem = element<8>(tile, tid);
    const auto src = vjgc<F4>(a.partial) + elem / 4;
    const uint32_t pitch = a.M * (D / 4);
    const F4 lo = Combine ? combine_quad(src, pitch) : load_nt(src);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (Combine) __builtin_amdgcn_sched_barrier(0);
#endif
    const F4 hi = Combine ? combine_quad(src + 1, pitch) : load_nt(src + 1);
    const U4 payload = pack(lo, hi);
    const uint32_t index = wire(a.M, a.epoch, a.me, elem) / 8;
#if defined(__HIPCC__)
    #pragma unroll
#endif
    for (uint32_t r = 0; r < b::kTp; ++r) {
        auto dst = vjg<U4>(a.peer_rx[r]) + index;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_nontemporal_store(payload, dst);
#else
        memcpy(dst, &payload, sizeof payload);
#endif
    }
}
// VJ_DS41_VERIFY_AR_OPT=1: one 4-element quad per task (M * quads tasks) instead of one
// 8-element pair per task (M * pushes).  Both the combine and the AR push now expose twice
// as many independent lanes for M=2..6 and each lane issues half as many 16-byte loads:
// the wire bytes, FP32 combine order and FP16 rounding are unchanged.  The 8-byte U2
// stores keep the exact same [bank][source][token][column] layout as push().
template<bool Combine = false>
VJ_FHD void push_opt(const ArArgs& a, uint32_t tile, uint32_t task) {
    const uint32_t elem = element<4>(tile, task);
    const auto src = vjgc<F4>(a.partial) + elem / 4;
    const uint32_t pitch = a.M * (D / 4);
    const F4 q = Combine ? combine_quad<false>(src, pitch) : load_nt(src);
    const U2 payload{pair(q[0], q[1]), pair(q[2], q[3])};
    const uint32_t index = wire(a.M, a.epoch, a.me, elem) / 4;
#if defined(__HIPCC__)
    #pragma unroll
#endif
    for (uint32_t r = 0; r < b::kTp; ++r) {
        auto dst = vjg<U2>(a.peer_rx[r]) + index;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_nontemporal_store(payload, dst);
#else
        memcpy(dst, &payload, sizeof payload);
#endif
    }
}

// A lane snapshots its quad across all four HC planes before any in-place store.
template<bool Moe>
VJ_FHD void consume_t(const ArArgs& a, uint32_t tile, uint32_t task, const Weights* mix) {
    const uint32_t m = task / quads, elem = element<4>(tile, task);
    const auto rx = vjgc<U2>(a.rx) + wire(a.M, a.epoch, 0, elem) / 4;
    const uint32_t pitch = a.M * (D / 4);
    const U2 x = load_nt(rx), y = load_nt(rx + pitch), z = load_nt(rx + 2 * pitch);
    const F4 f = reduce_t<Moe>(x, y, z);
    if constexpr (Moe) vjg<F4>(a.out)[elem / 4] = f;
    if (!a.hc) return;
    // Keep the 16 old HC values out of the half-decoding live range.
    auto hc = vjg<F4>(a.hc) + (elem + 3 * m * D) / 4;
    const F4 q0 = hc[0], q1 = hc[D / 4], q2 = hc[2 * D / 4], q3 = hc[3 * D / 4];
#if defined(__HIPCC__)
    #pragma nounroll
#endif
    for (uint32_t k = 0; k < 4; ++k)
        hc[k * (D / 4)] = update_t<Moe>(mix[4 * m + k], f, q0, q1, q2, q3);
}

VJ_FHD void consume(const ArArgs& a, uint32_t tile, uint32_t task, const Weights* mix) {
    if (a.write_out) consume_t<true>(a, tile, task, mix);
    else consume_t<false>(a, tile, task, mix);
}

// Called by every lane after the common publish/wait barrier. Only Mega has
// scratch verdicts; MoE aliases that kernarg with the reduced FP32 output.
template<bool Moe>
VJ_FHD void finish_t(const ArArgs& a, uint32_t tile, uint32_t tid, bool ok, const Weights* mix) {
    if constexpr (!Moe)
        if (!tid) vjg<Scratch>(a.scratch)->failed[tile] = !ok;
    if (!ok) return;
    // Two token rows per wave; at M > 8 the first waves pick up the tail.
#if defined(__HIPCC__)
    #pragma nounroll
#endif
    for (uint32_t task = tid; task < a.M * quads; task += kArV5Threads)
        consume_t<Moe>(a, tile, task, mix);
}

VJ_FHD void finish(const ArArgs& a, uint32_t tile, uint32_t tid, bool ok, const Weights* mix) {
    if (a.write_out) finish_t<true>(a, tile, tid, ok, mix);
    else finish_t<false>(a, tile, tid, ok, mix);
}

// AR_OPT finish: identical consumption and HC epilogue, with the M * quads task
// space stepped by the workgroup width so M = 2..12 covers every quad once.
template<bool Moe, uint32_t Threads = kArV5Threads>
VJ_FHD void finish_opt_t(const ArArgs& a, uint32_t tile, uint32_t tid, bool ok, const Weights* mix) {
    if constexpr (!Moe)
        if (!tid) vjg<Scratch>(a.scratch)->failed[tile] = !ok;
    if (!ok) return;
#if defined(__HIPCC__)
    #pragma nounroll
#endif
    for (uint32_t task = tid; task < a.M * quads; task += Threads)
        consume_t<Moe>(a, tile, task, mix);
}
VJ_FHD void finish_opt(const ArArgs& a, uint32_t tile, uint32_t tid, bool ok, const Weights* mix) {
    if (a.write_out) finish_opt_t<true>(a, tile, tid, ok, mix);
    else finish_opt_t<false>(a, tile, tid, ok, mix);
}
} // namespace vjds41split::v5
