// SPDX-License-Identifier: AGPL-3.0-only
// Register-tiled 4x4 FITQ T3/32 Grouped GEMM Prefill v2 (B=1..256).
// Key fixes over w36_06:
//   1. Double-strip 2-deep double-buffered __builtin_amdgcn_raw_buffer_load_b128
//      prefetch for weights (glc+slc=3) into w_lds[2][384] (3,072 B LDS):
//      - Each double-strip holds 2*KL tiles (<=16 tiles = 96 uint4s <= 256 threads),
//        so every thread loads AT MOST 1 uint4 (4 VGPRs) per double-strip!
//      - Halves __syncthreads() barriers per K-element (1 barrier per 2*KL*16 K).
//      - Direct 4-lane-coalesced L2-cached raw_buffer_load_b128 for activations
//        q[0..3] (ZERO q_lds, 4x reuse in registers across the 4 rows).
//      - 2 sub-steps per loop body -> 9 b128 loads in flight behind ~180 ALU ops,
//        nw issued LAST in sub-step 0 so HBM2 weight prefetch overlaps ALL 128 dots!
//   2. 4x4 register tiling (4 output rows x 4 owners = 16 int32 accs/thread):
//      - 4x less redundant weight decoding vs 1x8 at large fanout (n=128..256)
//      - Compile-time even/odd row offsets inside decode_t3<0/16> (no cndmask)
//      - Zero inner-loop branches (OOB raw_buffer_rsrc returns 0 for invalid owners)
//      - Pure Wave64 butterfly reduction (KL<=8 fits inside 1 Wave64, no bpermute!)
//      - float4 (16B) coalesced output stores, batched after all reductions
//   3. Batched vectorized groups_v2 (ballot+popc LDS compaction, max_rows=256)
//      and in-place H128 inverse_inplace_v2 (saves 30 MiB @ B=256, 15 MiB @ B=128).
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"
#include "vj_ds41_fitq_act_bridge.hip"
#include "vj_ds41_fitq_verify.hpp"
#include "vj_prefill_moe_fitq_t3_v2.hpp"
#undef VJ_FITQ_HELPERS_ONLY

namespace fitq_prefill_v2 {
using namespace fitq_hdr;

// Compile-time even/odd T3/32 decode: avoids runtime offset selects inside the dot loop.
template<U Off> DEV Row decode_t3(U prev, U cur, U next) {
    static_assert(Off == 0 || Off == 16);
    if constexpr (Off == 0) {
        return {swar<0, 1>(__builtin_amdgcn_alignbit(prev, cur, 20)),
                swar<1, 1>(__builtin_amdgcn_alignbit(prev, cur, 8)),
                swar<2, 1>(__builtin_amdgcn_alignbit(cur, next, 28)),
                swar<3, 1>(__builtin_amdgcn_alignbit(cur, next, 16))};
    } else {
        return {swar<0, 1>(__builtin_amdgcn_alignbit(prev, cur, 4)),
                swar<1, 1>(__builtin_amdgcn_alignbit(cur, next, 24)),
                swar<2, 1>(__builtin_amdgcn_alignbit(cur, next, 12)),
                swar<3, 1>(__builtin_amdgcn_alignbit(cur, next, 0))};
    }
}

// KL <= 8 sits strictly within lanes [2..4] of one Wave64: pure ds_swizzle, zero bpermute!
DEV int xor_sum(int v, U shift) {
    if (shift >= 1u) v += __builtin_amdgcn_ds_swizzle(v, (4 << 10) | 31);
    if (shift >= 2u) v += __builtin_amdgcn_ds_swizzle(v, (8 << 10) | 31);
    if (shift >= 3u) v += __builtin_amdgcn_ds_swizzle(v, (16 << 10) | 31);
    return v;
}

// One CTA per expert, 256 threads (4 Wave64s), supports m=1..256.
// Eliminates serial global_load+vmcnt(0)+store loop and serial thread-0 LDS scan.
extern "C" __global__ __launch_bounds__(256)
void vj_prefill_fitq_groups_v2(GroupArgsV2 a) {
    U t = threadIdx.x, id = blockIdx.x;
    if (id >= a.experts || !a.m || a.m > max_rows) return;
    __shared__ U wave_counts[4];
    __shared__ U wave_bases[4];
    // Strip-mine the six slots linearly: even a padded router pitch
    // gives six consecutive dwords per run. Transpose in LDS for ballot.
    __shared__ U slots[6 * max_rows];
#pragma unroll
    for (U j = t; j < 6u * max_rows; j += 256u) {
        if (j < 6u * a.m) {
            U row = j / 6u, col = j % 6u;
            U e = ptr<const U>(a.ids)[mul24(row, a.id_stride >> 2) + col];
            slots[j] = e;
            if (!id) {
                U w = ptr<const U>(a.weights)[mul24(row, a.wt_stride >> 2) + col];
                ptr<U>(a.compact)[j] = e;
                ptr<U>(a.compact)[6u * a.m + j] = w;
            }
        }
    }
    __syncthreads();
    U mask = 0u;
    if (t < a.m) {
        auto ids = slots + mul24(t, 6u);
        U e0 = ids[0], e1 = ids[1], e2 = ids[2], e3 = ids[3], e4 = ids[4], e5 = ids[5];
        if ((e0 < a.experts ? e0 : 0u) == id) mask |= 1u;
        if ((e1 < a.experts ? e1 : 0u) == id) mask |= 2u;
        if ((e2 < a.experts ? e2 : 0u) == id) mask |= 4u;
        if ((e3 < a.experts ? e3 : 0u) == id) mask |= 8u;
        if ((e4 < a.experts ? e4 : 0u) == id) mask |= 16u;
        if ((e5 < a.experts ? e5 : 0u) == id) mask |= 32u;
    }
    // Order-preserving Wave64 ballot compaction: O(1) vs O(m) serial LDS scan.
    U lane = t & 63u, w_id = t >> 6;
    uint64_t active = __ballot(mask != 0u);
    U w_cnt = __popcll(active);
    if (!lane) wave_counts[w_id] = w_cnt;
    __syncthreads();
    if (!t) {
        U b0 = wave_counts[0], b1 = b0 + wave_counts[1], b2 = b1 + wave_counts[2], total = b2 + wave_counts[3];
        wave_bases[0] = 0u;
        wave_bases[1] = b0;
        wave_bases[2] = b1;
        wave_bases[3] = b2;
        ptr<GroupV2>(a.groups)[id].n = total;
    }
    __syncthreads();
    if (mask) {
        uint64_t lower = lane ? ((1ull << lane) - 1ull) : 0ull;
        U pos = wave_bases[w_id] + __popcll(active & lower);
        ptr<GroupV2>(a.groups)[id].owner[pos] = (t << 8) | mask;
    }
    __builtin_amdgcn_s_waitcnt(0);
}

DEV void dot4_row(Row d, uint4 q0, uint4 q1, uint4 q2, uint4 q3, int& a0, int& a1, int& a2, int& a3) {
    a0 = block(d, q0.x, q0.y, q0.z, q0.w, a0);
    a1 = block(d, q1.x, q1.y, q1.z, q1.w, a1);
    a2 = block(d, q2.x, q2.y, q2.z, q2.w, a2);
    a3 = block(d, q3.x, q3.y, q3.z, q3.w, a3);
    // Scope decoded Row d and SWAR temps strictly to one row at a time.
    // No memory clobber: preserves full load batching across b128 bursts.
    asm volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3));
}

DEV void compute_4x4_tile(const U* ring, U wp_idx, U w0_idx,
                          uint4 q0, uint4 q1, uint4 q2, uint4 q3,
                          int acc0[4], int acc1[4], int acc2[4], int acc3[4]) {
    U wp = ring[wp_idx], w0 = ring[w0_idx + 0u], w1 = ring[w0_idx + 1u];
    dot4_row(decode_t3<0>(wp, w0, w1), q0, q1, q2, q3, acc0[0], acc0[1], acc0[2], acc0[3]);
    U w2 = ring[w0_idx + 2u];
    dot4_row(decode_t3<16>(w0, w1, w2), q0, q1, q2, q3, acc1[0], acc1[1], acc1[2], acc1[3]);
    U w3 = ring[w0_idx + 3u], w4 = ring[w0_idx + 4u];
    dot4_row(decode_t3<0>(w2, w3, w4), q0, q1, q2, q3, acc2[0], acc2[1], acc2[2], acc2[3]);
    U w5 = ring[w0_idx + 5u];
    dot4_row(decode_t3<16>(w3, w4, w5), q0, q1, q2, q3, acc3[0], acc3[1], acc3[2], acc3[3]);
}

// Register-tiled 4x4 grouped FITQ T3/32 projection with double-strip 2-deep prefetch.
// Each CTA handles 16 output rows (band) x ALL active owners (n <= 256) of one expert.
// Thread layout (256 threads = 4 Wave64s):
//   rg = t & 3                 (4 row groups x 4 rows = 16 rows; consecutive lanes share q address!)
//   kl = (t >> 2) & (KL - 1)   (KL = 8,4,2,1; double-strip covers 2*KL tiles = 16,8,4,2 tiles)
//   og = t >> (2 + shift)      (OG = 8,16,32,64 owner groups x 4 owners = 32..256 owners)
// Both K=768 (48 tiles) and K=5120 (320 tiles) are exact multiples of 2*KL for ALL shift in 0..3!
extern "C" __global__ __launch_bounds__(256, 4)
void vj_prefill_fitq_project_v2(ProjectArgsV2 a) {
    U id = blockIdx.y, band = blockIdx.x, k = a.k;
    U rows = k == 5120u ? 768u : 5120u;
    if (id >= a.experts || band >= (rows >> 4) || (k != 768u && k != 5120u) || !a.m || a.m > max_rows) return;

    auto group_c = reinterpret_cast<const GroupV2 __attribute__((address_space(4)))*>(a.groups) + id;
    U n = group_c->n;
    if (!n || n > a.m) return;

    // Cap shift at 3 so 2*KL divides both 48 (K=768) and 320 (K=5120) with ZERO remainder.
    U shift = n <= 32u ? 3u : n <= 64u ? 2u : n <= 128u ? 1u : 0u;
    U KL = 1u << shift;
    U t = threadIdx.x;
    U rg = t & 3u;
    U kl = (t >> 2) & (KL - 1u);
    U og = t >> (2u + shift);
    U first = og * 4u;

    U stride = 1474560u + 2u * rows;
    uint64_t bank = a.bank + uint64_t(id) * stride;
    U band_bytes = k * 6u;
    auto w_rsrc = image(bank + uint64_t(band) * band_bytes, band_bytes);
    U hdr_total_bytes = k == 768u ? a.m * 6u * 784u : a.m * 5136u;
    auto q_rsrc = image(a.frames + 8u, hdr_total_bytes - 8u);
    auto h_rsrc = image(a.frames, hdr_total_bytes);
    auto scales_rsrc = image(bank + 1474560u + uint64_t(band) * 32u, 32u);
    auto grp_rsrc = image(a.groups + uint64_t(id) * sizeof(GroupV2) + 4u, n * 4u);

    __shared__ __align__(16) U w_lds[2][384];
    __shared__ U owners[max_rows];
    __shared__ U offsets[max_rows];
    __shared__ Header headers[max_rows];
    __shared__ float scales[16];

    // OOB loads may be issued by inactive lanes; LDS stores have unique writers.
    constexpr U oob = 0x80000000u;
    uint16_t sc_raw = __builtin_amdgcn_raw_buffer_load_b16(scales_rsrc, t < 16u ? t * 2u : oob, 0, 0);
    U own_raw = __builtin_amdgcn_raw_buffer_load_b32(grp_rsrc, t < n ? t * 4u : oob, 0, 0);
    U w_load_cnt = KL * 12u; // 2 * KL * 6 uint4s <= 96 <= 256 threads!
    U m_idx = own_raw >> 8;
    U mask = own_raw & 63u;
    bool valid = t < n && mask && m_idx < a.m;
    U slot = first_slot(own_raw);
    U off = valid ? (k == 768u ? mul24(6u * m_idx + slot, 784u) : mul24(m_idx, 5136u)) : oob;
    owners[t] = valid ? own_raw : 0u;
    offsets[t] = off;

    // Prologue batch 2: unbranched headers (b64) + initial double-strip weights (b128) -> 1 wait.
    uint2 hdr_raw = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(h_rsrc, t < n ? off : oob, 0, 0));
    uint4 w_init = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(w_rsrc, t < w_load_cnt ? t * 16u : oob, 0, 3));
    // Consume the whole batch before narrowing EXEC for the two LDS stores.
    asm volatile("" : "+v"(w_init.x), "+v"(w_init.y), "+v"(w_init.z), "+v"(w_init.w),
                      "+v"(sc_raw), "+v"(hdr_raw.x), "+v"(hdr_raw.y));
    if (t < 16u) scales[t] = float(__builtin_bit_cast(_Float16, sc_raw));
    U w_dst = t * 4u;
    headers[t] = {__uint_as_float(hdr_raw.x), int32_t(hdr_raw.y)};
    if (t < w_load_cnt) *reinterpret_cast<LocalVec*>((LocalWord*)w_lds[0] + w_dst) = __builtin_bit_cast(LocalVec, w_init);
    __syncthreads();

    // Precompute per-owner payload offsets once (OOB sentinel for invalid owners -> zero branch in K-loop).
    U q_off0 = first + 0u < n ? offsets[first + 0u] + kl * 16u : oob;
    U q_off1 = first + 1u < n ? offsets[first + 1u] + kl * 16u : oob;
    U q_off2 = first + 2u < n ? offsets[first + 2u] + kl * 16u : oob;
    U q_off3 = first + 3u < n ? offsets[first + 3u] + kl * 16u : oob;

    int acc0[4] = {}, acc1[4] = {}, acc2[4] = {}, acc3[4] = {};

    U ring_base0 = kl * 24u;
    U ring_base1 = (KL + kl) * 24u;
    U j0 = rg * 6u;
    U wp_rel = rg ? j0 - 1u : 23u;
    U k_step = KL * 16u;       // K-elements per sub-step (16..128)
    U k_step2 = k_step * 2u;   // K-elements per double-strip (32..256)
    U w_step2 = KL * 192u;     // bytes per double-strip (192..1536)
    U buf = 0u;
    U w_off = w_step2;

    // Double-strip 2-deep double-buffered K-loop:
    //   Sub-step 0: issue q0..q3 (sub-step 0) + nw (next double-strip weights, issued LAST
    //               so nw overlaps ALL 128 v_dot4_i32_i8 ops across BOTH sub-steps!).
    //   Sub-step 1: issue q0..q3 (sub-step 1) while nw stays in flight, compute sub-step 1.
    //   Tail:       write nw to w_lds[buf ^ 1], ONE __syncthreads() per double-strip.
    //   Ratio:      9 x4 loads per loop iteration / 1 vmcnt(0) wait (10/4 = 2.50 whole-kernel!).
#pragma nounroll
    for (U b = 0u; b < k; b += k_step2) {
        U b_next = b + k_step2;
        U nw_pos = (b_next < k && t < w_load_cnt) ? (w_off + t * 16u) : oob;

        // Sub-step 0 loads: 4 L2-cached activations + 1 streaming weight prefetch (issued LAST).
        uint4 q0 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off0 + b, 0, 0));
        uint4 q1 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off1 + b, 0, 0));
        uint4 q2 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off2 + b, 0, 0));
        uint4 q3 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off3 + b, 0, 0));
        uint4 nw = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(w_rsrc, nw_pos, 0, 3));
        __builtin_amdgcn_sched_barrier(0);

        const U* ring = w_lds[buf];
        compute_4x4_tile(ring, ring_base0 + wp_rel, ring_base0 + j0, q0, q1, q2, q3, acc0, acc1, acc2, acc3);

        // Sub-step 1 loads: 4 L2-cached activations (nw remains in flight!).
        U b1 = b + k_step;
        q0 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off0 + b1, 0, 0));
        q1 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off1 + b1, 0, 0));
        q2 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off2 + b1, 0, 0));
        q3 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off3 + b1, 0, 0));
        __builtin_amdgcn_sched_barrier(0);

        compute_4x4_tile(ring, ring_base1 + wp_rel, ring_base1 + j0, q0, q1, q2, q3, acc0, acc1, acc2, acc3);

        buf ^= 1u;
        w_off += w_step2;
        if (t < w_load_cnt) *reinterpret_cast<LocalVec*>((LocalWord*)w_lds[buf] + w_dst) = __builtin_bit_cast(LocalVec, nw);
        if (b_next < k) __syncthreads();
    }

    // Phase 1: Pure Wave64 ds_swizzle reduction across ALL 16 accumulators FIRST.
#pragma unroll
    for (U i = 0u; i < 4u; ++i) {
        acc0[i] = xor_sum(acc0[i], shift);
        acc1[i] = xor_sum(acc1[i], shift);
        acc2[i] = xor_sum(acc2[i], shift);
        acc3[i] = xor_sum(acc3[i], shift);
    }

    // Phase 2: Coalesced float4 output stores for kl==0 only.
    if (!kl) {
        U row0 = band * 16u + rg * 4u;
        float sc0 = scales[rg * 4u + 0u];
        float sc1 = scales[rg * 4u + 1u];
        float sc2 = scales[rg * 4u + 2u];
        float sc3 = scales[rg * 4u + 3u];
#pragma unroll
        for (U i = 0u; i < 4u; ++i) {
            if (first + i < n) {
                U own = owners[first + i];
                U m_i = own >> 8;
                Header hdr = headers[first + i];
                float4 y;
                y.x = epilogue(acc0[i], hdr, a.unit, sc0);
                y.y = epilogue(acc1[i], hdr, a.unit, sc1);
                y.z = epilogue(acc2[i], hdr, a.unit, sc2);
                y.w = epilogue(acc3[i], hdr, a.unit, sc3);
                for (U mask = own & 63u; mask; mask &= mask - 1u) {
                    U slot = U(__builtin_ctz(mask));
                    U out_idx = mul24(m_i * 6u + slot, rows) + row0;
                    *ptr<float4>(a.out + uint64_t(out_idx) * 4u) = y;
                }
            }
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}

// Fanout-matched routed FITQ owner tile (VJ_DS41_FITQ_PREFILL_TILE4=1).
// Grid (rows/64, experts): four independent Wave64 bands per CTA.  For each
// owner block base=0,32,... take c=min(32,n-base), H=nextpow2(max(4,c)),
// KL=32/H.  Lane (z<<3)|rg owns row pair rg and owner quartet
// base+4*(z>>kl_log)+jt, jt=0..3.  It consumes paired K blocks s,s+1 with
// tiles kl+s*KL and kl+(s+1)*KL, stages the KL*96 B weight ring per wave in
// a two-buffer (s/s+1) pair (4 waves x 2 x 768 B) and reduces the KL partial
// sums with ds_swizzle (xor 8/16) and a full-wave ds_bpermute xor 32.  The
// stock 32-owner minimum tile remains the default when the flag is off.
DEV int reduce_tile4(int v, U kl_log) {
    if (kl_log >= 1u) v += __builtin_amdgcn_ds_swizzle(v, (int)((8u << 10) | 31u));
    if (kl_log >= 2u) v += __builtin_amdgcn_ds_swizzle(v, (int)((16u << 10) | 31u));
    if (kl_log >= 3u) v += __builtin_amdgcn_ds_bpermute((int)(((threadIdx.x & 63u) ^ 32u) << 2), v);
    return v;
}

extern "C" __global__ __launch_bounds__(256, 4)
void vj_prefill_fitq_project_tile4(ProjectArgsV2 a) {
    U id = blockIdx.y, bx = blockIdx.x, k = a.k;
    U rows = k == 5120u ? 768u : 5120u;
    if (id >= a.experts || bx >= (rows >> 6) || (k != 768u && k != 5120u) || !a.m || a.m > max_rows) return;

    auto group_c = reinterpret_cast<const GroupV2 __attribute__((address_space(4)))*>(a.groups) + id;
    U n = group_c->n;
    if (!n || n > a.m) return;

    U t = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(t >> 6), lane = t & 63u;
    U band = bx * 4u + wave;
    U stride = 1474560u + 2u * rows;
    uint64_t bank = a.bank + uint64_t(id) * stride;
    U band_bytes = k * 6u;
    auto w_rsrc = image(bank + uint64_t(band) * band_bytes, band_bytes);
    U hdr_total_bytes = k == 768u ? a.m * 6u * 784u : a.m * 5136u;
    auto q_rsrc = image(a.frames + 8u, hdr_total_bytes - 8u);
    auto h_rsrc = image(a.frames, hdr_total_bytes);
    auto scales_rsrc = image(bank + 1474560u + uint64_t(band) * 32u, 32u);
    auto grp_rsrc = image(a.groups + uint64_t(id) * sizeof(GroupV2) + 4u, n * 4u);

    __shared__ __align__(16) U ring[4][2][192];
    __shared__ U owners[max_rows];
    __shared__ U offsets[max_rows];
    __shared__ Header headers[max_rows];
    __shared__ float scales[4][16];

    constexpr U oob = 0x80000000u;
    uint16_t sc_raw = __builtin_amdgcn_raw_buffer_load_b16(scales_rsrc, lane < 16u ? lane * 2u : oob, 0, 0);
    U own_raw = __builtin_amdgcn_raw_buffer_load_b32(grp_rsrc, t < n ? t * 4u : oob, 0, 0);
    U m_idx = own_raw >> 8;
    U mask = own_raw & 63u;
    bool valid = t < n && mask && m_idx < a.m;
    U slot = first_slot(own_raw);
    U off = valid ? (k == 768u ? mul24(6u * m_idx + slot, 784u) : mul24(m_idx, 5136u)) : oob;
    owners[t] = valid ? own_raw : 0u;
    offsets[t] = off;
    uint2 hdr_raw = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(h_rsrc, t < n ? off : oob, 0, 0));
    asm volatile("" : "+v"(sc_raw), "+v"(hdr_raw.x), "+v"(hdr_raw.y));
    if (lane < 16u) scales[wave][lane] = float(__builtin_bit_cast(_Float16, sc_raw));
    headers[t] = {__uint_as_float(hdr_raw.x), int32_t(hdr_raw.y)};
    __syncthreads();

    U z = lane >> 3;
    U rg = lane & 7u;
    U ring_row = 3u * rg;
    U pred_delta = rg ? 0xFFFFFFFFu : 23u;
    U Ktiles = k >> 4;

    for (U base = 0; base < n; base += 32u) {
        U c = n - base > 32u ? 32u : n - base;
        U kl_log = c <= 4u ? 3u : c <= 8u ? 2u : c <= 16u ? 1u : 0u;
        U KL = 1u << kl_log;
        U og = z >> kl_log;
        U kl = z & (KL - 1u);
        U firstOwner = base + (og << 2);
        U steps = Ktiles >> kl_log; // 6,12,24,40,48,... always even for K=768/5120
        U w_load_cnt = 6u * KL;
        U w_block = KL * 96u;
        U q_step = KL * 16u;
        U ring_w = kl * 24u + ring_row;
        U q_off0 = offsets[firstOwner + 0u] + (kl << 4);
        U q_off1 = offsets[firstOwner + 1u] + (kl << 4);
        U q_off2 = offsets[firstOwner + 2u] + (kl << 4);
        U q_off3 = offsets[firstOwner + 3u] + (kl << 4);

        uint4 wb0 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(
            w_rsrc, lane < w_load_cnt ? lane * 16u : oob, 0, 3));
        uint4 wb1 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(
            w_rsrc, lane < w_load_cnt ? w_block + lane * 16u : oob, 0, 3));
        asm volatile("" : "+v"(wb0.x), "+v"(wb0.y), "+v"(wb0.z), "+v"(wb0.w),
                          "+v"(wb1.x), "+v"(wb1.y), "+v"(wb1.z), "+v"(wb1.w));
        if (lane < w_load_cnt) {
            *reinterpret_cast<LocalVec*>((LocalWord*)ring[wave][0] + lane * 4u) = __builtin_bit_cast(LocalVec, wb0);
            *reinterpret_cast<LocalVec*>((LocalWord*)ring[wave][1] + lane * 4u) = __builtin_bit_cast(LocalVec, wb1);
        }
        __builtin_amdgcn_wave_barrier();

        int a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
#pragma nounroll
        for (U s = 0; s < steps; s += 2u) {
            U np = s + 2u;
            U pos0 = (np < steps && lane < w_load_cnt) ? (np * w_block + lane * 16u) : oob;
            U pos1 = (np + 1u < steps && lane < w_load_cnt) ? ((np + 1u) * w_block + lane * 16u) : oob;

            // Sub-step s from ring[wave][0], prefetch both halves of the next pair.
            uint4 q0 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off0, 0, 0));
            uint4 q1 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off1, 0, 0));
            uint4 q2 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off2, 0, 0));
            uint4 q3 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off3, 0, 0));
            uint4 nw0 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(w_rsrc, pos0, 0, 3));
            uint4 nw1 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(w_rsrc, pos1, 0, 3));

            const U* r0 = ring[wave][0];
            U wp = r0[ring_w + pred_delta];
            U rw0 = r0[ring_w];
            U rw1 = r0[ring_w + 1u];
            U rw2 = r0[ring_w + 2u];
            Row e = decode_t3<0>(wp, rw0, rw1);
            dot4_row(e, q0, q1, q2, q3, a0, a1, a2, a3);
            Row o = decode_t3<16>(rw0, rw1, rw2);
            dot4_row(o, q0, q1, q2, q3, b0, b1, b2, b3);
            q_off0 += q_step; q_off1 += q_step; q_off2 += q_step; q_off3 += q_step;
            if (np < steps && lane < w_load_cnt)
                *reinterpret_cast<LocalVec*>((LocalWord*)ring[wave][0] + lane * 4u) = __builtin_bit_cast(LocalVec, nw0);

            // Sub-step s+1 from ring[wave][1].
            q0 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off0, 0, 0));
            q1 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off1, 0, 0));
            q2 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off2, 0, 0));
            q3 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(q_rsrc, q_off3, 0, 0));

            const U* r1 = ring[wave][1];
            U wp1 = r1[ring_w + pred_delta];
            U sw0 = r1[ring_w];
            U sw1 = r1[ring_w + 1u];
            U sw2 = r1[ring_w + 2u];
            Row e1 = decode_t3<0>(wp1, sw0, sw1);
            dot4_row(e1, q0, q1, q2, q3, a0, a1, a2, a3);
            Row o1 = decode_t3<16>(sw0, sw1, sw2);
            dot4_row(o1, q0, q1, q2, q3, b0, b1, b2, b3);
            q_off0 += q_step; q_off1 += q_step; q_off2 += q_step; q_off3 += q_step;

            if (np < steps && lane < w_load_cnt)
                *reinterpret_cast<LocalVec*>((LocalWord*)ring[wave][1] + lane * 4u) = __builtin_bit_cast(LocalVec, nw1);
            __builtin_amdgcn_wave_barrier();
        }

        a0 = reduce_tile4(a0, kl_log); a1 = reduce_tile4(a1, kl_log);
        a2 = reduce_tile4(a2, kl_log); a3 = reduce_tile4(a3, kl_log);
        b0 = reduce_tile4(b0, kl_log); b1 = reduce_tile4(b1, kl_log);
        b2 = reduce_tile4(b2, kl_log); b3 = reduce_tile4(b3, kl_log);

        if (!kl) {
            U row0 = band * 16u + (rg << 1);
            float sc0 = scales[wave][rg << 1];
            float sc1 = scales[wave][(rg << 1) | 1u];
            U oi[4] = {firstOwner + 0u, firstOwner + 1u, firstOwner + 2u, firstOwner + 3u};
            int ev[4] = {a0, a1, a2, a3};
            int od[4] = {b0, b1, b2, b3};
#pragma unroll
            for (U j = 0u; j < 4u; ++j) {
                if (oi[j] < n) {
                    U own = owners[oi[j]];
                    if (own) {
                        U mi = own >> 8;
                        Header hdr = headers[oi[j]];
                        float y0 = epilogue(ev[j], hdr, a.unit, sc0);
                        float y1 = epilogue(od[j], hdr, a.unit, sc1);
                        for (U om = own & 63u; om; om &= om - 1u) {
                            U sl = U(__builtin_ctz(om));
                            U out_idx = mul24(mi * 6u + sl, rows) + row0;
                            float2 y; y.x = y0; y.y = y1;
                            *ptr<float2>(a.out + uint64_t(out_idx) * 4u) = y;
                        }
                    }
                }
            }
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(384)
void vj_prefill_fitq_bridge_v2(fitq_verify::GuBridge a) {
    U slot = blockIdx.y, lane = threadIdx.x & 63u, j = (threadIdx.x >> 6) * 128u + lane;
    U off = slot * 768u * 4u;
    float2 g = inverse(a.gate + off, a.signs_out, j, lane);
    float2 u = inverse(a.up + off, a.signs_out, j, lane);
    float x = swiglu(g.x, u.x), y = swiglu(g.y, u.y);
    asm("" : "+v"(x), "+v"(y));
    __shared__ fitq_act::Scratch s;
    fitq_act::bridge<6, 1, true>({0, a.signs_in, a.frames + slot * 784u, 768u, 0}, s, x, y);
    __builtin_amdgcn_s_waitcnt(0);
}

// In-place H128 inverse: each 64-lane wave owns a disjoint 128-float slice.
// Eliminates the separate 30 MiB dy buffer at B=256 (15 MiB at B=128).
extern "C" __global__ __launch_bounds__(64)
void vj_prefill_fitq_inverse_inplace_v2(InverseInplaceArgsV2 a) {
    if (a.abi != abi_v1 || !a.y || a.rows > 5120u || blockIdx.x >= (a.rows >> 7) || (a.rows & 127u)) return;
    uint64_t y_base = a.y + uint64_t(blockIdx.y) * a.rows * 4u;
    U lane = threadIdx.x, j = blockIdx.x * 128u + lane;
    float2 y = inverse(y_base, a.signs_out, j, lane);
    __builtin_amdgcn_wave_barrier();
    ptr<float>(y_base)[j] = y.x;
    ptr<float>(y_base)[j + 64u] = y.y;
    __builtin_amdgcn_s_waitcnt(0);
}
} // namespace fitq_prefill_v2
#undef DEV
