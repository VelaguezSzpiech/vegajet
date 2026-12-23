// SPDX-License-Identifier: AGPL-3.0-only
// DeepSeek-H: vj_vm_bar0_ar_batch -- one launch, M tokens, multi-workgroup, 8-rows-per-lane BAR0 AllReduce.
//
//   grid  = tiles * splits      (tiles = ceil(rows / tile_rows) -- 18 for rows = 4608, tile_rows = 256)
//   block = 256 threads
//
// Per tile t (= wg / splits):
//   1. push: this workgroup's share of tile t for ALL M tokens to every peer's slot [me], one 16 B
//            dwordx4 store per 8-row group (FP16 wire) or two (FP32 wire). Groups are token-major
//            inside the tile, so 32 consecutive lanes cover exactly one token's 256 rows -- one
//            contiguous 512 B peer write per token per peer.
//   2. arrive (only when splits > 1): the last arriving workgroup of the tile takes over steps 3-4.
//   3. drain + ONE system release fence + ONE flag set (flag [me][t] = epoch on every peer) + ONE
//            bounded poll of every sender's flag. This covers all M tokens: the M = 1 AllReduce pays
//            this fixed cost once per token, here it is paid once for the whole chunk.
//   4. reduce this card's receive buffer for the whole tile, cards summed in card order, then either
//            FP32 `out` rows or the Q8 tail (q8 / s8) exactly as vj_hy4_post_straight.hip's exchange().
//
// No mutable byte is read with a caching load: peer payloads and flags are glc (+ slc) loads, so no
// buffer_wbinvl1 is ever needed and vj_isa_scan's buffer_wbinvl1 / lds_dword counters stay 0.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "ops/kernels/vj_vm_ar.hpp"
#include "vj_vm_bar0_ar_batch.hpp"

namespace {
namespace ar = vegajet::vmar;
namespace ab = vegajet::vmar;
using Op = ab::ArBatchDesc;

using u4 = uint32_t __attribute__((ext_vector_type(4)));  // a 16 B wire group (LLVM asm operand / nontemporal store target)

#define DEV __device__ __forceinline__

constexpr uint32_t kThreads = 256u;
constexpr uint64_t kTimeoutTicks = 200000000ull;  // s_memrealtime 100 MHz: 2.0 s, clock-rate independent

// Peer-written 16 B (one receive-buffer group: 8 FP16 rows, or 4 FP32 rows). glc: never served from a
// stale L1 line. Issued without a wait so a reduce keeps its n cards in flight, as
// vmar::ar_reduce_tile does.
DEV u4 ld16(uint64_t a) {
    u4 w;
    asm volatile("global_load_dwordx4 %0, %1, off glc slc" : "=v"(w) : "v"(a) : "memory");
    return w;
}
DEV void wait_vm0() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
DEV uint32_t poll_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
// One 16 B peer store (a BAR0 write: fire and forget, no waitcnt so a tile's stores pipeline).
// glc + slc: the value must reach the point the peers' glc loads read, not linger in L1.
DEV void store16(uint64_t a, u4 w) { __builtin_nontemporal_store(w, reinterpret_cast<u4*>(a)); }
// fmax over the four lanes that share one 32-row quantisation block (ds_swizzle xor 1, xor 2). max is
// exact and commutative, so the block scale and every code match the 32-lane version bit for bit.
DEV float quad_max(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x041F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x081F)));
    return v;
}
// One Q8 code of vj_hy4_post_straight.hip quant(), including its non-finite-inverse fallback.
DEV int8_t qcode(float v, float inverse, float mx, bool ok) {
    const float scaled = ok ? v * inverse : (v / mx) * 127.f;
    return int8_t(max(-127, min(127, __float2int_rn(scaled))));
}
// One FP16 wire group -> 8 FP32 sums, cards added in card order (((c0 + c1) + c2)), as
// vmar::ar_reduce_elem does, so a batch row is bit-identical to the M = 1 row it replaces.
DEV float hsum3(uint32_t a, uint32_t b, uint32_t c, uint32_t n, uint32_t sh) {
    float s = ar::ar_f16_to_f32(uint16_t(a >> sh));
    s += ar::ar_f16_to_f32(uint16_t(b >> sh));
    if (n > 2u) s += ar::ar_f16_to_f32(uint16_t(c >> sh));
    return s;
}
// vj_hy4_post_straight.hip quant() for the 8 rows a lane owns. The values are passed by value:
// a pointer to a local array would force a private segment (the gate requires 0 B of scratch).
DEV void quant8(float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7, uint32_t i0,
                int8_t* q, float* sc) {
    float mx = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                     fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    mx = quad_max(mx);
    const float inverse = mx > 0.f ? 127.f / mx : 0.f;
    const float scale = mx / 127.f;
    const bool ok = isfinite(inverse);
    int8_t* o = q + i0;
    o[0] = qcode(v0, inverse, mx, ok);
    o[1] = qcode(v1, inverse, mx, ok);
    o[2] = qcode(v2, inverse, mx, ok);
    o[3] = qcode(v3, inverse, mx, ok);
    o[4] = qcode(v4, inverse, mx, ok);
    o[5] = qcode(v5, inverse, mx, ok);
    o[6] = qcode(v6, inverse, mx, ok);
    o[7] = qcode(v7, inverse, mx, ok);
    if (!(i0 & 31u)) sc[i0 >> 5] = scale;
}
}  // namespace

// ------------------------------------------------------------------------------------------------------------------
// Same 24 B kernarg ABI as every other Hy4 batch kernel: {desc, M, pos0, status}, so
// hidden_block_count_x lands at +24 and the host dispatches with kernarg_bytes = 24.
// ------------------------------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void vj_vm_bar0_ar_batch(const Op* __restrict__ desc, uint32_t M,
                                                                        uint32_t /*pos0*/,
                                                                        uint32_t* __restrict__ status) {
    using CK = __attribute__((address_space(4))) const Op;
    // Read straight out of the constant kernarg segment: a 192 B local copy of the descriptor is what
    // put the first build at private_segment_fixed_size = 208 (the gate requires 0 B of scratch).
    const CK& d = *reinterpret_cast<CK*>(reinterpret_cast<uint64_t>(desc));
    const uint32_t t = threadIdx.x, wg = blockIdx.x;
    // Uniform guards: every workgroup decides identically, so none can wait on one that returned.
    if (M != d.M || !ab::ar_batch_fits(d) || d.epoch == 0u || d.partial == 0u || d.out == 0u || d.rx == 0u ||
        d.flag == 0u || (d.splits > 1u && d.counters == 0u)) {
        if (t == 0u && status) atomicOr(status, 1u);
        return;
    }
    const uint32_t splits = d.splits, tiles = ab::ar_batch_tiles(d);
    // A grid shorter than tiles * splits would leave a tile never pushed, and every card would then spin
    // on that tile's flag until the timeout. Refuse instead (uniform across workgroups).
    if (uint32_t(gridDim.x) < tiles * splits) {
        if (t == 0u && status) atomicOr(status, 1u);
        return;
    }
    const uint32_t tile = wg / splits, slice = wg - tile * splits;
    if (tile >= tiles) return;
    const uint32_t r0 = tile * d.tile_rows, rows = ab::ar_batch_tile_rows(d, tile);
    const uint32_t ng = rows >> 3u;  // 8-row groups in this tile
    const uint32_t Mv = d.M, groups = Mv * ng;
    const bool fp32wire = d.wire == ab::kArWireF32;
    const bool quant = r0 < d.q8_rows;
    const uint32_t epoch = d.epoch;

    // ---- 1. push this workgroup's share of the tile: every token, every peer --------------------------------------
    for (uint32_t i = slice * kThreads + t; i < groups; i += splits * kThreads) {
        const uint32_t m = i / ng, g = i - m * ng;
        const uint32_t r = r0 + (g << 3);
        const float* src = reinterpret_cast<const float*>(ab::ar_batch_elem(d.partial, d.part_st, m, r));
        uint32_t w[8];
        if (fp32wire) {
#pragma unroll
            for (uint32_t e = 0; e < 8u; ++e) w[e] = __float_as_uint(src[e]);
        } else {
#pragma unroll
            for (uint32_t q = 0; q < 2u; ++q) {
                w[2u * q] = uint32_t(ar::ar_f32_to_f16(src[4u * q + 0u])) |
                            (uint32_t(ar::ar_f32_to_f16(src[4u * q + 1u])) << 16);
                w[2u * q + 1u] = uint32_t(ar::ar_f32_to_f16(src[4u * q + 2u])) |
                                 (uint32_t(ar::ar_f32_to_f16(src[4u * q + 3u])) << 16);
            }
        }
        u4 w0, w1;
        w0.x = w[0]; w0.y = w[1]; w0.z = w[2]; w0.w = w[3];
        w1.x = w[4]; w1.y = w[5]; w1.z = w[6]; w1.w = w[7];
#pragma unroll
        for (uint32_t c = 0; c < ab::kArBatchMaxCards; ++c) {
            if (c >= d.n) break;
            const uint64_t dst = d.peer_rx[c] + ab::ar_batch_slot(d, c, m, r);
            store16(dst, w0);
            if (fp32wire) store16(dst + 16u, w1);
        }
    }
    // Every store this workgroup issued must be in flight before anyone may flag on its behalf.
    wait_vm0();
    __syncthreads();

    // ---- 2. one arrival per workgroup of the tile; the last arrival owns flags + reduce ---------------------------
    if (splits > 1u) {
        __shared__ uint32_t s_last;
        if (t == 0u) {
            __atomic_thread_fence(__ATOMIC_RELEASE);
            s_last = (atomicInc(reinterpret_cast<unsigned*>(d.counters) + tile, splits - 1u) == splits - 1u) ? 1u : 0u;
        }
        __syncthreads();
        if (!s_last) return;
    }

    // ---- 3. ONE fence, ONE flag set, ONE poll -- for all M tokens -------------------------------------------------
    __shared__ uint32_t s_timeout;
    if (t == 0u) s_timeout = 0u;
    // Lane c publishes this card's flag on card c, then waits for card c's flag on this card.
    if (t < d.n) {
        wait_vm0();
        ar::ar_fence_system();  // w29 Trap 1: s_waitcnt vmcnt(0) + __threadfence_system(); a RELEASE fence is NOT system scope on gfx906
        using Global = uint32_t __attribute__((address_space(1)))*;
        auto dst = reinterpret_cast<Global>(d.peer_flag[t]) + uint32_t(ab::ar_batch_flag(d, d.me, tile) / 4u);
        __atomic_store_n(dst, epoch, __ATOMIC_RELEASE);
    }
    __syncthreads();
    if (t < d.n) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(d.flag) + uint32_t(ab::ar_batch_flag(d, t, tile) / 4u);
        const uint64_t start = ar::ar_clock();
        for (uint32_t spin = 0;; ++spin) {
            const uint32_t seen = poll_u32(src);
            if (int32_t(seen - epoch) >= 0) break;
            if (ar::ar_clock() - start >= kTimeoutTicks || ar::ar_spin_abort(status, spin)) {
                ar::ar_note_site(status, ar::kSiteArTile, (t << 6) | (tile & 63u), epoch);
                if (t == 0u) s_timeout = 1u;
                break;
            }
            ar::ar_pause();
        }
    }
    __syncthreads();
    if (s_timeout) {
        if (t == 0u && status) atomicOr(status, 2u);
        return;
    }
    // No acquire fence: every peer payload below is read with glc (+ slc), so no L1 line can be stale
    // (the M=1 hy4 exchange() relies on exactly this and has no buffer_wbinvl1 either).
    wait_vm0();

    // ---- 4. reduce this card's receive buffer: M tokens, cards summed in card order --------------------------------
    for (uint32_t i = t; i < groups; i += kThreads) {
        const uint32_t m = i / ng, g = i - m * ng;
        const uint32_t r = r0 + (g << 3);
        float v0, v1, v2, v3, v4, v5, v6, v7;
        if (!fp32wire) {
            const u4 g0 = ld16(d.rx + ab::ar_batch_slot(d, 0u, m, r));
            const u4 g1 = ld16(d.rx + ab::ar_batch_slot(d, 1u, m, r));
            const u4 g2 = d.n > 2u ? ld16(d.rx + ab::ar_batch_slot(d, 2u, m, r)) : u4{0u, 0u, 0u, 0u};
            wait_vm0();
            const uint32_t wa[4] = {g0.x, g0.y, g0.z, g0.w};
            const uint32_t wb[4] = {g1.x, g1.y, g1.z, g1.w};
            const uint32_t wc[4] = {g2.x, g2.y, g2.z, g2.w};
            v0 = hsum3(wa[0], wb[0], wc[0], d.n, 0u);
            v1 = hsum3(wa[0], wb[0], wc[0], d.n, 16u);
            v2 = hsum3(wa[1], wb[1], wc[1], d.n, 0u);
            v3 = hsum3(wa[1], wb[1], wc[1], d.n, 16u);
            v4 = hsum3(wa[2], wb[2], wc[2], d.n, 0u);
            v5 = hsum3(wa[2], wb[2], wc[2], d.n, 16u);
            v6 = hsum3(wa[3], wb[3], wc[3], d.n, 0u);
            v7 = hsum3(wa[3], wb[3], wc[3], d.n, 16u);
        } else {
            v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = 0.f;
#pragma unroll
            for (uint32_t ci = 0; ci < ab::kArBatchMaxCards; ++ci) {
                if (ci >= d.n) break;
                const uint64_t at = d.rx + ab::ar_batch_slot(d, ci, m, r);
                const u4 g0 = ld16(at), g1 = ld16(at + 16u);
                wait_vm0();
                v0 += __uint_as_float(g0.x); v1 += __uint_as_float(g0.y);
                v2 += __uint_as_float(g0.z); v3 += __uint_as_float(g0.w);
                v4 += __uint_as_float(g1.x); v5 += __uint_as_float(g1.y);
                v6 += __uint_as_float(g1.z); v7 += __uint_as_float(g1.w);
            }
        }
        if (quant) {
            quant8(v0, v1, v2, v3, v4, v5, v6, v7, r, reinterpret_cast<int8_t*>(d.q8 + uint64_t(m) * d.q8_st),
                   reinterpret_cast<float*>(d.s8 + uint64_t(m) * d.s8_st));
        } else {
            u4 o0, o1;
            o0.x = __float_as_uint(v0); o0.y = __float_as_uint(v1);
            o0.z = __float_as_uint(v2); o0.w = __float_as_uint(v3);
            o1.x = __float_as_uint(v4); o1.y = __float_as_uint(v5);
            o1.z = __float_as_uint(v6); o1.w = __float_as_uint(v7);
            const uint64_t o = ab::ar_batch_elem(d.out, d.out_st, m, r);
            store16(o, o0);
            store16(o + 16u, o1);
        }
    }
    wait_vm0();
}
