// SPDX-License-Identifier: AGPL-3.0-only
// DS41 compressed-sparse-attention minimal parity objects, gfx906 (wave64).
//
// Kernels:
//   vj_ds41_rope_tail : adjacent-pair complex RoPE on the last 64 dims of each row, sign +1 / -1
//   vj_ds41_fp4_row   : E2M1 quantiser, mode 0 = E8M0 scale per 32 -> dequantised fp32 row (ikey/iq),
//                       mode 1 = E4M3 scale per 16 -> packed 288 B compressed row (cmp)
//   vj_ds41_pool      : ratio-1 RMS norm, or ratio-r softmax-gated pool with per-slot state
//   vj_ds41_idx_score : score[t] = sum_h relu(iq[h] . ikey[t]) * iw[h] * dim^-1/2 * heads^-1/2
//   vj_ds41_idx_select: deterministic top-min(512,n) ascending padded with -1, plus 2048x8 candidate mask
//                       build/use modes (block_of_8, newest block pinned, -inf blocks dropped)
//   vj_ds41_csa_attn  : 256-thread workgroups (4 waves), 5.1 KiB LDS (E4M3/E2M1 decode LUTs + staged
//                       selection), single-pass FlashDecoding online softmax (each KV row decoded once via
//                       conflict-free LDS LUTs), exact active window/compressed span, attends window +
//                       selected compressed rows, K=V=decoded row, sink unscaled in denominator only, BF16
//                       output with inverse RoPE on the tail. ABI = vjds41spec::MlaLatentArgs (128 B, pos at
//                       72). Grid = local_heads * wph: wph=1 single-workgroup; wph=2..4 deterministic Split-KV
//                       (VJ_DS41_CSA_SPLITKV=1, default wph=4 -> 256 WGs; workspace pointer in a.os, identical
//                       954,368 B vjmla_abi::kSplitWsBytes layout/barrier lines). The host shrinks the grid to
//                       64 WGs for pos < 128 (csa_attn_grid_x). When the active span is small
//                       (total_active <= 64) and wph > 1, sp > 0 returns before any barrier/partial traffic
//                       and sp 0 attends the whole span directly (zero grid barrier / workspace round-trip).
//
// MlaLatentArgs usage (128 B, pos at 72): qh fp32 [64][512], win rows stride 528 B, cmp rows stride
// 288 B, sel i32 [512] (skip if -1 or >= cmp_visible), sink fp32 [64], rope inv_freq[32] fp32,
// status u32 (set to 1 on a bad shape). flags bit0: oq is BF16 [64][512] and os is unused; otherwise
// oq is E4M3 [64][512] and os is E8M0 [64][16]. pad carries the compression ratio r; when r > 0 the
// kernel derives cmp_visible = (pos + 1) / r, otherwise it uses the cmp_visible field.
//
// All numeric primitives live in vj_ds41_csa_common.hpp and are shared by the device kernels and the
// offline CPU replay below (compiled with -DVJ_DS41_CSA_CPU_EMU). No inline assembly, no flat accesses.
#include "vj_ds41_spec_abi.hpp"
#include "vj_ds41_csa_common.hpp"
#include "vj_mla_attn_abi.hpp"

// Object split (per-object .text < 24,576 B):
//   VJ_DS41_CSA_PART 0 (default) all baseline kernels; 1 core ops; 2 csa_attn; 3 short-context ultra;
//   4 verify RoPE/ring; 5 verify CSA; 6 verify Split-KV partial/reduce.
#ifndef VJ_DS41_CSA_PART
#define VJ_DS41_CSA_PART 0
#endif
#define VJ_CSA_WANT_CORE (VJ_DS41_CSA_PART == 0 || VJ_DS41_CSA_PART == 1)
#if VJ_DS41_CSA_PART == 8 && defined(VJ_DS41_CSA_SLOT_BUILD)
#define VJ_CSA_WANT_ATTN 1
#else
#define VJ_CSA_WANT_ATTN (VJ_DS41_CSA_PART == 0 || VJ_DS41_CSA_PART == 2)
#endif

#if VJ_DS41_CSA_PART == 4 || VJ_DS41_CSA_PART == 6
#include "vj_ds41_verify_rope_ring_m.hiph"
#endif

#define VJ_CSA_WANT_VERIFY (VJ_DS41_CSA_PART == 5 || VJ_DS41_CSA_PART == 6 || VJ_DS41_CSA_PART == 8)
#if !defined(VJ_DS41_CSA_CPU_EMU) && (VJ_CSA_WANT_ATTN || VJ_DS41_CSA_PART == 3 || VJ_CSA_WANT_VERIFY)
#if !VJ_CSA_WANT_ATTN
#define VJMLA_NO_LEGACY_ASM
#endif
#include "vj_mla_attn_common.hpp"
#endif

namespace {

VJ_CSA_HD bool csa_resolve_row(const vjds41spec::MlaLatentArgs& a, uint32_t t, uint32_t cmp_visible,
                               csa_gcu8** row, bool* iswin) {
    if (t < 128u) {
        const uint32_t slot = (a.pos + 1u + t) % 128u;
        if (slot <= a.pos) {
            *row = (csa_gcu8*)(uintptr_t)a.win + (size_t)slot * (size_t)a.win_stride;
            *iswin = true;
            return true;
        }
        return false;
    }
    const uint32_t j = t - 128u;
    const int32_t idx = ((csa_gi32*)(uintptr_t)a.sel)[j];
    if (idx < 0 || (uint32_t)idx >= cmp_visible) return false;
    *row = (csa_gcu8*)(uintptr_t)a.cmp + (size_t)(uint32_t)idx * (size_t)a.cmp_stride;
    *iswin = false;
    return true;
}

VJ_CSA_HD uint32_t csa_head0(const vjds41spec::MlaLatentArgs& a) {
    return (a.flags & vjds41spec::kMlaHead0Mask) >> vjds41spec::kMlaHead0Shift;
}
VJ_CSA_HD uint32_t csa_local_heads(const vjds41spec::MlaLatentArgs& a) {
    const uint32_t lh = (a.flags & vjds41spec::kMlaHeadsMask) >> vjds41spec::kMlaHeadsShift;
    return lh ? lh : a.heads;
}
VJ_CSA_HD bool csa_validate_args(const vjds41spec::MlaLatentArgs& a, uint32_t* cmp_visible_out) {
    if (!a.status || !a.qh || !a.win || !a.cmp || !a.sel || !a.sink || !a.rope || !a.oq) return false;
    if (!(a.flags & 1u) && !a.os) return false;
    if (a.heads == 0u || a.heads > 64u || a.lat != 512u || a.rope_dim != 64u || a.window != 128u) return false;
    const uint32_t h0 = csa_head0(a), lh = csa_local_heads(a);
    if (!lh || h0 + lh > a.heads) return false;
    if (a.win_slots < 128u || a.win_stride < 528u || a.cmp_stride < 288u) return false;
    if (a.n_sel > 512u) return false;
    if (!(a.softmax_scale > 0.0f) || !(a.softmax_scale < 1.0f)) return false;
    if (a.pad > 16u) return false;
    if (cmp_visible_out) {
        *cmp_visible_out = (a.pad > 0u) ? ((a.pos + 1u) / a.pad) : a.cmp_visible;
    }
    return true;
}

VJ_CSA_HD uint32_t block_key_from_scores(const float* score, uint32_t n, uint32_t bs, uint32_t b, uint32_t last) {
    if (b == last) return 0xff800000u;  // +inf ordered key: newest block always pinned
    float mx = vj_csa::neg_inf_f();
    const uint32_t lo = b * bs;
    uint32_t hi = lo + bs;
    if (hi > n) hi = n;
    for (uint32_t t = lo; t < hi; ++t) {
        const float v = score[t];
        if (v > mx) mx = v;
    }
    return vj_csa::float_key(mx);
}

// VJ_DS41_FAST_MISC=1 shared caches: one array is reused for block keys during the candidate-mask
// build and for position keys during the top-k select (sequential phases, one 256-thread workgroup).
#if defined(VJ_MACRO_SELECT)
// Narrow macro windows: histogram and key cache together must fit 12 KiB.
constexpr uint32_t kFastMiscKeyCap = 2048u;
#elif defined(VJ_VERIFY_M12)
// Keep the wide selector below 16 KiB including hist, shv and slist. Longer
// rows already have an exact uncached key path. Leave M<=6 and raw unchanged.
constexpr uint32_t kFastMiscKeyCap = 3072u;
#else
constexpr uint32_t kFastMiscKeyCap = 4096u;
#endif
constexpr uint32_t kFastMiscNegInfKey = 0x007fffffu;  // float_key(-inf)

}  // namespace

#if !defined(VJ_DS41_CSA_CPU_EMU)

#if VJ_CSA_WANT_CORE || VJ_DS41_CSA_PART == 7
#if VJ_DS41_CSA_PART == 7
#include "vj_ds41_verify_idx.hpp"
#define VJ_IDX_BODY __device__ __forceinline__ void
#else
#define VJ_IDX_BODY extern "C" __global__ __launch_bounds__(256) void
// ---------------------------------------------------------------------------------------------------------------
// 1. rope_tail: last 64 dims, adjacent pairs; table = inv_freq[32] floats, sign < 0 is inverse/conjugate.
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void vj_ds41_rope_tail(
    float* __restrict__ x, uint32_t rows, uint32_t dim, uint32_t pos,
    const float* __restrict__ table, int32_t sign) {
    if (dim < 64u) return;
    const uint32_t total = rows * 32u;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const uint32_t r = i >> 5;
        const uint32_t pair = i & 31u;
        const uint32_t at = r * dim + (dim - 64u) + 2u * pair;
        const float angle = (float)pos * table[pair];
        float s, c;
        vj_csa::sincosf_local(angle, &s, &c);
        if (sign < 0) s = -s;
        const float x0 = x[at];
        const float x1 = x[at + 1u];
        x[at] = x0 * c - x1 * s;
        x[at + 1u] = x0 * s + x1 * c;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 1b. rope_tail_multi: VJ_DS41_ROPE_FUSE=1. Batches up to kRopeMultiMax independent rope_tail tasks (same
//     adjacent-pair tail-64 complex rotation, per-task pointer / rows / dim / pos / table / sign) into ONE launch.
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void vj_ds41_rope_tail_multi(vjds41spec::RopeMultiArgs a) {
    const uint32_t n = a.n < vjds41spec::kRopeMultiMax ? a.n : vjds41spec::kRopeMultiMax;
    uint32_t total = 0u;
    for (uint32_t t = 0u; t < n; ++t)
        if (a.dim[t] >= 64u) total += a.rows[t] * 32u;
    const uint32_t step = gridDim.x * blockDim.x;
    for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < total; g += step) {
        uint32_t t = 0u, off = 0u;
        for (; t < n; ++t) {
            const uint32_t cnt = a.dim[t] >= 64u ? a.rows[t] * 32u : 0u;
            if (g < off + cnt) break;
            off += cnt;
        }
        if (t >= n) continue;
        const uint32_t local = g - off;
        const uint32_t r = local >> 5;
        const uint32_t pair = local & 31u;
        const uint32_t dim = a.dim[t];
        const uint32_t at = r * dim + (dim - 64u) + 2u * pair;
        csa_gcf32* table = (csa_gcf32*)(uintptr_t)a.table[t];
        const float angle = (float)a.pos[t] * table[pair];
        float s, c;
        vj_csa::sincosf_local(angle, &s, &c);
        if (a.sign[t] < 0) s = -s;
        csa_gf32* x = (csa_gf32*)(uintptr_t)a.x[t];
        const float x0 = x[at];
        const float x1 = x[at + 1u];
        x[at] = x0 * c - x1 * s;
        x[at + 1u] = x0 * s + x1 * c;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 1c. rope_ring_fused: VJ_DS41_FUSE_ROPE_RING=1. Combines the batched rope_tail tasks with the fp32 -> bf16 ->
//     ring quantise/store pass of task `ring_task` into ONE launch. Rope-only work-groups skip that task; the
//     ring work-groups rotate its row(s) in place and write the window / chunk rows (bytes identical to
//     vj_ds41_rope_tail_multi + vj_ds41_ring_fuse).
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void vj_ds41_rope_ring_fused(vjds41spec::RopeRingFusedArgs a) {
    const uint32_t n = a.rope.n < vjds41spec::kRopeMultiMax ? a.rope.n : vjds41spec::kRopeMultiMax;
    const uint32_t ring_task = a.ring_task < n ? a.ring_task : 0u;
    const uint32_t nvec = a.m * (a.D >> 2);
    const uint32_t ring_wgs = (nvec + blockDim.x - 1u) / blockDim.x;
    const uint32_t rope_wgs = gridDim.x > ring_wgs ? gridDim.x - ring_wgs : 0u;
    if (blockIdx.x >= rope_wgs) {
        const uint32_t j = (blockIdx.x - rope_wgs) * blockDim.x + threadIdx.x;
        if (j >= nvec) return;
        const uint32_t nb = a.D >> 5;
        const uint32_t gb = j >> 3;
        const uint32_t sub = j & 7u;
        const uint32_t t = gb / nb;
        const uint32_t b = gb - t * nb;
        const uint32_t pos = a.start_pos + t;
        const uint32_t end_pos = a.start_pos + a.m;
        const bool keep = !(a.ring_slots && end_pos > a.ring_slots && pos < end_pos - a.ring_slots);
        csa_gcf32* src = (csa_gcf32*)(uintptr_t)a.rope.x[ring_task];
        csa_gf32* srcw = (csa_gf32*)(uintptr_t)a.rope.x[ring_task];
        const uint32_t d0 = b * 32u + sub * 4u;
        const size_t base = (size_t)t * a.D + d0;
        float x0 = src[base], x1 = src[base + 1u], x2 = src[base + 2u], x3 = src[base + 3u];
        if (b >= nb - 2u) {  // the last 64 columns are the adjacent-pair RoPE tail
            const uint32_t tail0 = a.D - 64u;
            const uint32_t pair0 = (d0 - tail0) >> 1;
            csa_gcf32* tab = (csa_gcf32*)(uintptr_t)a.rope.table[ring_task];
            const float rpos = (float)a.rope.pos[ring_task];
            const int32_t sign = a.rope.sign[ring_task];
            float s, c;
            vj_csa::sincosf_local(rpos * tab[pair0], &s, &c);
            if (sign < 0) s = -s;
            const float o0 = x0 * c - x1 * s;
            const float o1 = x0 * s + x1 * c;
            vj_csa::sincosf_local(rpos * tab[pair0 + 1u], &s, &c);
            if (sign < 0) s = -s;
            const float o2 = x2 * c - x3 * s;
            const float o3 = x2 * s + x3 * c;
            srcw[base] = o0; srcw[base + 1u] = o1; srcw[base + 2u] = o2; srcw[base + 3u] = o3;
            x0 = o0; x1 = o1; x2 = o2; x3 = o3;
        }
        if (!keep) return;
        // Exact vj_ds41_f32_to_bf16 RNE/NaN-quiet casts, packed as 4 bf16 values.
        const uint32_t w01 = (uint32_t)vj_csa::f32_to_bf16(x0) | ((uint32_t)vj_csa::f32_to_bf16(x1) << 16);
        const uint32_t w23 = (uint32_t)vj_csa::f32_to_bf16(x2) | ((uint32_t)vj_csa::f32_to_bf16(x3) << 16);
        float amax = 0.0f;
        {
            float v = vj_csa::absf(vj_csa::bf16_to_f32((uint16_t)(w01 & 0xffffu))); amax = v > amax ? v : amax;
            v = vj_csa::absf(vj_csa::bf16_to_f32((uint16_t)(w01 >> 16))); amax = v > amax ? v : amax;
            v = vj_csa::absf(vj_csa::bf16_to_f32((uint16_t)(w23 & 0xffffu))); amax = v > amax ? v : amax;
            v = vj_csa::absf(vj_csa::bf16_to_f32((uint16_t)(w23 >> 16))); amax = v > amax ? v : amax;
        }
        float mm = __shfl_xor(amax, 1, 64); amax = mm > amax ? mm : amax;
        mm = __shfl_xor(amax, 2, 64); amax = mm > amax ? mm : amax;
        mm = __shfl_xor(amax, 4, 64); amax = mm > amax ? mm : amax;
        amax = amax > 1e-4f ? amax : 1e-4f;
        const uint32_t sb32 = vj_csa::f2u(amax * (1.0f / 448.0f));
        const int ce = (int)((sb32 >> 23) & 0xffu) - 127 + ((sb32 & 0x7fffffu) != 0u ? 1 : 0);
        const float sc = vj_csa::pow2i(ce), inv_sc = vj_csa::pow2i(-ce);
        const uint32_t slot = a.ring_slots ? pos % a.ring_slots : t;
        if (a.fmt == 0u) {  // kFmtBf16: [slots][D] bf16 codes
            float q = vj_csa::bf16_to_f32((uint16_t)(w01 & 0xffffu)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            uint32_t lo = (uint32_t)vj_csa::f32_to_bf16(vj_csa::e4m3_rne_ring(q) * sc);
            q = vj_csa::bf16_to_f32((uint16_t)(w01 >> 16)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            lo |= (uint32_t)vj_csa::f32_to_bf16(vj_csa::e4m3_rne_ring(q) * sc) << 16;
            q = vj_csa::bf16_to_f32((uint16_t)(w23 & 0xffffu)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            uint32_t hi = (uint32_t)vj_csa::f32_to_bf16(vj_csa::e4m3_rne_ring(q) * sc);
            q = vj_csa::bf16_to_f32((uint16_t)(w23 >> 16)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            hi |= (uint32_t)vj_csa::f32_to_bf16(vj_csa::e4m3_rne_ring(q) * sc) << 16;
            csa_gu16* d = (csa_gu16*)(uintptr_t)(a.ring_dst + (size_t)slot * a.D * 2u +
                                                 (size_t)(b * 32u + sub * 4u) * 2u);
            d[0] = (uint16_t)lo; d[1] = (uint16_t)(lo >> 16);
            d[2] = (uint16_t)hi; d[3] = (uint16_t)(hi >> 16);
        } else {  // kFmtFp8E4m3: [D e4m3][D/32 e8m0]
            float q = vj_csa::bf16_to_f32((uint16_t)(w01 & 0xffffu)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            uint32_t packed = (uint32_t)vj_csa::e4m3_code_ring(vj_csa::e4m3_rne_ring(q));
            q = vj_csa::bf16_to_f32((uint16_t)(w01 >> 16)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            packed |= (uint32_t)vj_csa::e4m3_code_ring(vj_csa::e4m3_rne_ring(q)) << 8;
            q = vj_csa::bf16_to_f32((uint16_t)(w23 & 0xffffu)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            packed |= (uint32_t)vj_csa::e4m3_code_ring(vj_csa::e4m3_rne_ring(q)) << 16;
            q = vj_csa::bf16_to_f32((uint16_t)(w23 >> 16)) * inv_sc;
            q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
            packed |= (uint32_t)vj_csa::e4m3_code_ring(vj_csa::e4m3_rne_ring(q)) << 24;
            const uint64_t row_va = a.ring_dst + (size_t)slot * (a.D + nb);
            csa_gu8* row = (csa_gu8*)(uintptr_t)row_va;
            const uint64_t d_va = row_va + b * 32u + sub * 4u;
            if ((d_va & 3u) == 0u) {
                *((csa_gu32*)(uintptr_t)d_va) = packed;
            } else {
                csa_gu8* d = (csa_gu8*)(uintptr_t)d_va;
                d[0] = (uint8_t)packed; d[1] = (uint8_t)(packed >> 8);
                d[2] = (uint8_t)(packed >> 16); d[3] = (uint8_t)(packed >> 24);
            }
            if (sub == 0u) row[a.D + b] = (uint8_t)(ce + 127);
        }
        return;
    }
    uint32_t total = 0u;
    for (uint32_t t = 0u; t < n; ++t)
        if (t != ring_task && a.rope.dim[t] >= 64u) total += a.rope.rows[t] * 32u;
    const uint32_t step = rope_wgs * blockDim.x;
    for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < total; g += step) {
        uint32_t t = 0u, off = 0u;
        for (; t < n; ++t) {
            if (t == ring_task) continue;
            const uint32_t cnt = a.rope.dim[t] >= 64u ? a.rope.rows[t] * 32u : 0u;
            if (g < off + cnt) break;
            off += cnt;
        }
        if (t >= n) continue;
        const uint32_t local = g - off;
        const uint32_t r = local >> 5;
        const uint32_t pair = local & 31u;
        const uint32_t dim = a.rope.dim[t];
        const size_t at = (size_t)r * dim + (dim - 64u) + 2u * pair;
        csa_gcf32* table = (csa_gcf32*)(uintptr_t)a.rope.table[t];
        const float angle = (float)a.rope.pos[t] * table[pair];
        float s, c;
        vj_csa::sincosf_local(angle, &s, &c);
        if (a.rope.sign[t] < 0) s = -s;
        csa_gf32* x = (csa_gf32*)(uintptr_t)a.rope.x[t];
        const float x0 = x[at];
        const float x1 = x[at + 1u];
        x[at] = x0 * c - x1 * s;
        x[at + 1u] = x0 * s + x1 * c;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 2. fp4_row: mode 0 = E8M0-32 dequantised fp32 output, mode 1 = E4M3-16 packed bytes.
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void vj_ds41_fp4_row(
    const float* __restrict__ src, void* __restrict__ dst, uint32_t rows, uint32_t dim,
    uint32_t mode, uint32_t dst_stride) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t step = gridDim.x * blockDim.x;
    if (mode == 0u) {
        if (dim == 0u || (dim & 31u)) return;
        const uint32_t nb = dim >> 5;
        const uint32_t total = rows * nb;
        for (uint32_t i = tid; i < total; i += step) {
            const uint32_t r = i / nb;
            const uint32_t b = i - r * nb;
            const float* srow = src + (size_t)r * dim + b * 32u;
            float* drow = (float*)dst + (size_t)r * dim + b * 32u;
            float amax = 0.0f;
#pragma unroll 1
            for (int j = 0; j < 32; ++j) {
                const float a = vj_csa::absf(srow[j]);
                if (a > amax) amax = a;
            }
            const float floor_v = 6.0f * vj_csa::pow2i(-126);
            if (amax < floor_v) amax = floor_v;
            float s;
            vj_csa::e8m0_ceil_byte(amax * (1.0f / 6.0f), &s);
#pragma unroll 1
            for (int j = 0; j < 32; ++j) {
                float t = srow[j] / s;
                if (t > 6.0f) t = 6.0f;
                if (t < -6.0f) t = -6.0f;
                drow[j] = vj_csa::e2m1_dec(vj_csa::e2m1_enc(t)) * s;
            }
        }
        return;
    }
    if (mode == 1u) {
        if (dim == 0u || (dim & 15u)) return;
        const uint32_t nb = dim >> 4;
        const uint32_t row_bytes = (dim >> 1) + (dim >> 4);
        const uint32_t stride = dst_stride ? dst_stride : row_bytes;
        const uint32_t total = rows * nb;
        for (uint32_t i = tid; i < total; i += step) {
            const uint32_t r = i / nb;
            const uint32_t b = i - r * nb;
            const float* srow = src + (size_t)r * dim + b * 16u;
            uint8_t* drow = (uint8_t*)dst + (size_t)r * stride;
            float amax = 0.0f;
#pragma unroll 1
            for (int j = 0; j < 16; ++j) {
                const float a = vj_csa::absf(srow[j]);
                if (a > amax) amax = a;
            }
            const float floor_v = 6.0f * vj_csa::pow2i(-9);
            if (amax < floor_v) amax = floor_v;
            const uint8_t sc = vj_csa::e4m3_enc(amax / 6.0f);
            const float sv = vj_csa::e4m3_dec(sc);
#pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                float t0 = srow[2 * j] / sv;
                float t1 = srow[2 * j + 1] / sv;
                if (t0 > 6.0f) t0 = 6.0f;
                if (t0 < -6.0f) t0 = -6.0f;
                if (t1 > 6.0f) t1 = 6.0f;
                if (t1 < -6.0f) t1 = -6.0f;
                const uint8_t c0 = vj_csa::e2m1_enc(t0);
                const uint8_t c1 = vj_csa::e2m1_enc(t1);
                drow[b * 8u + j] = (uint8_t)((c0 & 0x0fu) | ((c1 & 0x0fu) << 4));
            }
            drow[(dim >> 1) + b] = sc;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 3. pool: ratio 1 -> RMSNorm(value); ratio r -> store value/gate in pool[pos%r], pool when complete.
// ---------------------------------------------------------------------------------------------------------------
#endif
VJ_IDX_BODY vj_ds41_pool(
    const float* __restrict__ value, const float* __restrict__ gate, const float* __restrict__ norm_w,
    float* __restrict__ pool, float* __restrict__ lat, uint32_t pos, uint32_t ratio, uint32_t dim, float eps) {
    __shared__ float red[4];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    if (ratio == 0u || dim == 0u) return;
    if (ratio == 1u) {
        float acc = 0.0f;
        for (uint32_t d = tid; d < dim; d += 256u) {
            const float v = value[d];
            acc += v * v;
        }
#pragma unroll
        for (uint32_t m = 32u; m >= 1u; m >>= 1) acc += __shfl_xor(acc, (int)m, 64);
        if (lane == 0u) red[wave] = acc;
        __syncthreads();
        const float sum = red[0] + red[1] + red[2] + red[3];
        const float rstd = vj_csa::rsqrtf_local(sum / (float)dim + eps);
        for (uint32_t d = tid; d < dim; d += 256u) lat[d] = value[d] * rstd * norm_w[d];
        return;
    }
    const uint32_t slot = pos % ratio;
    const size_t base = (size_t)slot * 2u * dim;
    for (uint32_t d = tid; d < dim; d += 256u) {
        pool[base + d] = value[d];
        pool[base + dim + d] = gate[d];
    }
    __syncthreads();
    if (((pos + 1u) % ratio) != 0u) return;
    float acc = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) {
        float mg = pool[dim + d];
        for (uint32_t s = 1u; s < ratio; ++s) {
            const float g = pool[(size_t)s * 2u * dim + dim + d];
            if (g > mg) mg = g;
        }
        float den = 0.0f;
        for (uint32_t s = 0u; s < ratio; ++s) {
            const float g = pool[(size_t)s * 2u * dim + dim + d];
            den += expf(g - mg);
        }
        float pv = 0.0f;
        for (uint32_t s = 0u; s < ratio; ++s) {
            const float g = pool[(size_t)s * 2u * dim + dim + d];
            const float v = pool[(size_t)s * 2u * dim + d];
            pv += (expf(g - mg) / den) * v;
        }
        lat[d] = pv;
        acc += pv * pv;
    }
#pragma unroll
    for (uint32_t m = 32u; m >= 1u; m >>= 1) acc += __shfl_xor(acc, (int)m, 64);
    if (lane == 0u) red[wave] = acc;
    __syncthreads();
    const float sum = red[0] + red[1] + red[2] + red[3];
    const float rstd = vj_csa::rsqrtf_local(sum / (float)dim + eps);
    for (uint32_t d = tid; d < dim; d += 256u) lat[d] = lat[d] * rstd * norm_w[d];
}

// ---------------------------------------------------------------------------------------------------------------
// 4. idx_score: grid = n, block = 256; 8 lanes per head, head-dots reduced in lane groups.
// ---------------------------------------------------------------------------------------------------------------
VJ_IDX_BODY vj_ds41_idx_score(
    const float* __restrict__ iq, const float* __restrict__ ikey, const float* __restrict__ iw,
    float* __restrict__ score, uint32_t n, uint32_t heads, uint32_t dim) {
    __shared__ float hs[32];
    const uint32_t t = blockIdx.x;
    if (t >= n || dim == 0u || heads == 0u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t head_lane = tid >> 3;
    const uint32_t lane8 = tid & 7u;
    float my = 0.0f;
    for (uint32_t hb = 0u; hb < heads; hb += 32u) {
        const uint32_t h = hb + head_lane;
        float dot = 0.0f;
        if (h < heads) {
            const float* q = iq + (size_t)h * dim;
            const float* k = ikey + (size_t)t * dim;
            for (uint32_t d = lane8; d < dim; d += 8u) dot += q[d] * k[d];
        }
        dot += __shfl_xor(dot, 1, 64);
        dot += __shfl_xor(dot, 2, 64);
        dot += __shfl_xor(dot, 4, 64);
        if (h < heads && lane8 == 0u) my += (dot > 0.0f ? dot : 0.0f) * iw[h];
    }
    if (lane8 == 0u) hs[head_lane] = my;
    __syncthreads();
    if (tid == 0u) {
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < 32; ++h) s += hs[h];
        const float factor = 1.0f / sqrtf((float)dim * (float)heads);
        score[t] = s * factor;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 5. idx_select: one workgroup; 4-pass radix top-k with index-order tie break.
//    flags bit0 = build per-position candidate mask (block_size x topk_blocks, newest block pinned),
//    flags bit1 = mask scores with cand_mask bytes before top-k.
// ---------------------------------------------------------------------------------------------------------------
#if VJ_CSA_WANT_CORE
#ifdef VJ_IQ_INDEX_BASE
// Same suffix rank as idx_select_fast, without its 16 KiB key cache.
// Call between the existing histogram publication and result barriers.
__device__ __forceinline__ void iq_index_digit(const uint32_t* hist, uint32_t* result,
                                               uint32_t remaining, uint32_t tid) {
    if (tid >= 64) return;
    const uint32_t d = 255 - 4 * tid;
    const uint32_t a = hist[d], b = hist[d-1], c = hist[d-2], e = hist[d-3];
    const uint32_t count = a + b + c + e;
    uint32_t end = count;
#pragma unroll
    for (unsigned delta = 1; delta < 64; delta *= 2) {
        uint32_t prev = __shfl_up(end, delta, 64);
        if (tid >= delta) end += prev;
    }
    if (remaining > end-count && remaining <= end) {
        const uint32_t rank = remaining - (end-count);
        const uint32_t skip = (rank>a) + (rank>a+b) + (rank>a+b+c);
        result[0] = d - skip;
        result[1] = rank - (skip==0 ? 0 : skip==1 ? a : skip==2 ? a+b : a+b+c);
    }
}
#endif
extern "C" __global__ __launch_bounds__(256) void vj_ds41_idx_select(
    const float* __restrict__ score, int32_t* __restrict__ sel, uint8_t* __restrict__ cand_mask,
    uint32_t n, uint32_t flags, uint32_t block_size, uint32_t topk_blocks) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t shv[8];
    __shared__ int32_t slist[512];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;

    if ((flags & 1u) && cand_mask && n > 0u) {
        const uint32_t bs = block_size ? block_size : 8u;
        const uint32_t kblocks = topk_blocks ? topk_blocks : 2048u;
        const uint32_t nb = (n + bs - 1u) / bs;
        const uint32_t last = (n - 1u) / bs;
        const uint32_t kb = kblocks < nb ? kblocks : nb;
        uint32_t prefix = 0u, remaining = kb;
        for (int pass = 3; pass >= 0; --pass) {
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t sh = (uint32_t)pass * 8u;
            for (uint32_t b = tid; b < nb; b += 256u) {
                const uint32_t key = block_key_from_scores(score, n, bs, b, last);
                const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
                if (match) atomicAdd(&hist[(key >> sh) & 255u], 1u);
            }
            __syncthreads();
#ifdef VJ_IQ_INDEX_BASE
            iq_index_digit(hist, shv, remaining, tid);
#else
            if (tid == 0u) {
                uint32_t d = 255u, acc = 0u;
                while (true) {
                    if (acc + hist[d] >= remaining || d == 0u) break;
                    acc += hist[d];
                    --d;
                }
                shv[0] = d;
                shv[1] = remaining - acc;
            }
#endif
            __syncthreads();
            prefix = (prefix << 8) | shv[0];
            remaining = shv[1];
        }
        const uint32_t thr = prefix;
        const uint32_t rem = remaining;
        uint32_t tie_seen = 0u;
        for (uint32_t b0 = 0u; b0 < nb; b0 += 256u) {
            const uint32_t b = b0 + tid;
            const bool valid = b < nb;
            uint32_t key = 0u;
            if (valid) key = block_key_from_scores(score, n, bs, b, last);
            const bool tie = valid && (key == thr);
            const uint64_t bt = __ballot(tie);
            const uint32_t before = (uint32_t)__popcll(bt & ((1ull << lane) - 1ull));
            if (lane == 0u) hist[wave] = (uint32_t)__popcll(bt);
            __syncthreads();
            uint32_t off = 0u, total = 0u;
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (w < wave) off += hist[w];
                total += hist[w];
            }
            __syncthreads();
            if (valid) {
                bool keep = (key > thr) || (tie && (tie_seen + off + before < rem));
                if (key == 0x007fffffu) keep = false;  // drop -inf blocks (newest pinned is +inf)
                const uint32_t lo = b * bs;
                for (uint32_t i = 0u; i < bs; ++i) {
                    const uint32_t pt = lo + i;
                    if (pt < n) cand_mask[pt] = keep ? 1u : 0u;
                }
            }
            tie_seen += total;
            __syncthreads();
        }
    }

    if (n == 0u) {
        for (uint32_t j = tid; j < 512u; j += 256u) sel[j] = -1;
        return;
    }

    const uint32_t kth = n < 512u ? n : 512u;
    uint32_t prefix = 0u, remaining = kth;
    for (int pass = 3; pass >= 0; --pass) {
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t sh = (uint32_t)pass * 8u;
        for (uint32_t t = tid; t < n; t += 256u) {
            float f = score[t];
            if ((flags & 2u) && cand_mask && !cand_mask[t]) f = vj_csa::neg_inf_f();
            const uint32_t key = vj_csa::float_key(f);
            const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
            if (match) atomicAdd(&hist[(key >> sh) & 255u], 1u);
        }
        __syncthreads();
#ifdef VJ_IQ_INDEX_BASE
        iq_index_digit(hist, shv, remaining, tid);
#else
        if (tid == 0u) {
            uint32_t d = 255u, acc = 0u;
            while (true) {
                if (acc + hist[d] >= remaining || d == 0u) break;
                acc += hist[d];
                --d;
            }
            shv[0] = d;
            shv[1] = remaining - acc;
        }
#endif
        __syncthreads();
        prefix = (prefix << 8) | shv[0];
        remaining = shv[1];
    }
    const uint32_t thr = prefix;
    const uint32_t rem = remaining;
    uint32_t tie_seen = 0u, list_cnt = 0u;
    for (uint32_t c0 = 0u; c0 < n; c0 += 256u) {
        const uint32_t t = c0 + tid;
        const bool valid = t < n;
        uint32_t key = 0u;
        if (valid) {
            float f = score[t];
            if ((flags & 2u) && cand_mask && !cand_mask[t]) f = vj_csa::neg_inf_f();
            key = vj_csa::float_key(f);
        }
        const bool tie = valid && (key == thr);
        const uint64_t bt = __ballot(tie);
        const uint32_t before_t = (uint32_t)__popcll(bt & ((1ull << lane) - 1ull));
        if (lane == 0u) hist[wave] = (uint32_t)__popcll(bt);
        __syncthreads();
        uint32_t off_t = 0u, total_t = 0u;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (w < wave) off_t += hist[w];
            total_t += hist[w];
        }
        __syncthreads();
        const bool take = valid && ((key > thr) || (tie && (tie_seen + off_t + before_t < rem)));
        const uint64_t bs = __ballot(take);
        const uint32_t before_s = (uint32_t)__popcll(bs & ((1ull << lane) - 1ull));
        if (lane == 0u) hist[wave] = (uint32_t)__popcll(bs);
        __syncthreads();
        uint32_t off_s = 0u, total_s = 0u;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (w < wave) off_s += hist[w];
            total_s += hist[w];
        }
        if (take) {
            const uint32_t pos = list_cnt + off_s + before_s;
            if (pos < 512u) slist[pos] = (int32_t)t;
        }
        list_cnt += total_s;
        tie_seen += total_t;
        __syncthreads();
    }
    for (uint32_t j = tid; j < 512u; j += 256u) sel[j] = (j < list_cnt) ? slist[j] : -1;
}


// ---------------------------------------------------------------------------------------------------------------
// 5b. fp4_row_fast: VJ_DS41_FAST_MISC=1. Same math as vj_ds41_fp4_row, but every block is a coalesced
//     lane group (32 lanes for mode 0, 16 for mode 1) instead of one lane serially loading its whole block.
// ---------------------------------------------------------------------------------------------------------------
#endif
VJ_IDX_BODY vj_ds41_fp4_row_fast(
    const float* __restrict__ src, void* __restrict__ dst, uint32_t rows, uint32_t dim,
    uint32_t mode, uint32_t dst_stride) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (mode == 0u) {
        if (dim == 0u || (dim & 31u)) return;
        const uint32_t nb = dim >> 5;
        const uint32_t total = rows * nb;
        const uint32_t group = tid >> 5;
        if (group >= total) return;
        const uint32_t lane = tid & 31u;
        const uint32_t r = group / nb;
        const uint32_t b = group - r * nb;
        const float* srow = src + (size_t)r * dim + b * 32u;
        float* drow = (float*)dst + (size_t)r * dim + b * 32u;
        const float x = srow[lane];
        float amax = vj_csa::absf(x);
#pragma unroll
        for (uint32_t off = 16u; off >= 1u; off >>= 1) {
            const float o = __shfl_xor(amax, static_cast<int>(off), 32);
            if (o > amax) amax = o;
        }
        const float floor_v = 6.0f * vj_csa::pow2i(-126);
        if (amax < floor_v) amax = floor_v;
        float s;
        vj_csa::e8m0_ceil_byte(amax * (1.0f / 6.0f), &s);
        float t = x / s;
        if (t > 6.0f) t = 6.0f;
        if (t < -6.0f) t = -6.0f;
        drow[lane] = vj_csa::e2m1_dec(vj_csa::e2m1_enc(t)) * s;
        return;
    }
    if (mode == 1u) {
        if (dim == 0u || (dim & 15u)) return;
        const uint32_t nb = dim >> 4;
        const uint32_t row_bytes = (dim >> 1) + (dim >> 4);
        const uint32_t stride = dst_stride ? dst_stride : row_bytes;
        const uint32_t total = rows * nb;
        const uint32_t group = tid >> 4;
        if (group >= total) return;
        const uint32_t lane = tid & 15u;
        const uint32_t r = group / nb;
        const uint32_t b = group - r * nb;
        const float* srow = src + (size_t)r * dim + b * 16u;
        const float x = srow[lane];
        float amax = vj_csa::absf(x);
#pragma unroll
        for (uint32_t off = 8u; off >= 1u; off >>= 1) {
            const float o = __shfl_xor(amax, static_cast<int>(off), 16);
            if (o > amax) amax = o;
        }
        const float floor_v = 6.0f * vj_csa::pow2i(-9);
        if (amax < floor_v) amax = floor_v;
        const uint8_t sc = vj_csa::e4m3_enc(amax / 6.0f);
        const float sv = vj_csa::e4m3_dec(sc);
        float t = x / sv;
        if (t > 6.0f) t = 6.0f;
        if (t < -6.0f) t = -6.0f;
        const uint8_t c = vj_csa::e2m1_enc(t);
        const uint8_t c1 = static_cast<uint8_t>(__shfl_xor(c, 1, 16));
        uint8_t* drow = (uint8_t*)dst + (size_t)r * stride;
        if ((lane & 1u) == 0u)
            drow[b * 8u + (lane >> 1)] = (uint8_t)((c & 0x0fu) | ((c1 & 0x0fu) << 4));
        if (lane == 0u) drow[(dim >> 1) + b] = sc;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 5c. idx_select_fast: VJ_DS41_FAST_MISC=1. Same exact four-pass radix top-k / candidate-mask contract as
//     vj_ds41_idx_select, with the block keys cached once in shared memory during the candidate build, the
//     score keys cached once for top-k (n <= 4096), and the histogram threshold found by a 64-lane suffix scan
//     instead of a 256-iteration serial loop in thread 0.
// ---------------------------------------------------------------------------------------------------------------
#if !defined(VJ_IQ_INDEX_BASE) || VJ_DS41_CSA_PART != 1
VJ_IDX_BODY vj_ds41_idx_select_fast(
    const float* __restrict__ score, int32_t* __restrict__ sel, uint8_t* __restrict__ cand_mask,
    uint32_t n, uint32_t flags, uint32_t block_size, uint32_t topk_blocks) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t shv[8];
    __shared__ int32_t slist[512];
    __shared__ uint32_t keys[kFastMiscKeyCap];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;

    if ((flags & 1u) && cand_mask && n > 0u) {
        const uint32_t bs = block_size ? block_size : 8u;
        const uint32_t kblocks = topk_blocks ? topk_blocks : 2048u;
        const uint32_t nb = (n + bs - 1u) / bs;
        const uint32_t last = (n - 1u) / bs;
        const uint32_t kb = kblocks < nb ? kblocks : nb;
        const bool cache_blocks = nb <= kFastMiscKeyCap;
        if (cache_blocks) {
            for (uint32_t b = tid; b < nb; b += 256u)
                keys[b] = block_key_from_scores(score, n, bs, b, last);
            __syncthreads();
        }
        uint32_t prefix = 0u, remaining = kb;
        for (int pass = 3; pass >= 0; --pass) {
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t sh = (uint32_t)pass * 8u;
            for (uint32_t b = tid; b < nb; b += 256u) {
                const uint32_t key = cache_blocks ? keys[b] : block_key_from_scores(score, n, bs, b, last);
                const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
                if (match) atomicAdd(&hist[(key >> sh) & 255u], 1u);
            }
            __syncthreads();
            if (tid < 64u) {
                const uint32_t g = hist[4u * tid] + hist[4u * tid + 1u] + hist[4u * tid + 2u] + hist[4u * tid + 3u];
                uint32_t p = g;
#pragma unroll
                for (uint32_t off = 1u; off < 64u; off <<= 1) {
                    const uint32_t v = __shfl_up(p, static_cast<int>(off), 64);
                    if (tid >= off) p += v;
                }
                const uint32_t total = __shfl(p, 63, 64);
                const uint32_t target = total - remaining;
                const uint32_t prev = p - g;
                if (p > target && prev <= target) {
                    uint32_t acc = prev;
                    uint32_t d = 4u * tid;
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        acc += hist[4u * tid + i];
                        if (acc > target) { d = 4u * tid + i; break; }
                    }
                    shv[0] = d;
                    shv[1] = acc - target;
                }
            }
            __syncthreads();
            prefix = (prefix << 8) | shv[0];
            remaining = shv[1];
        }
        const uint32_t thr = prefix;
        const uint32_t rem = remaining;
        uint32_t tie_seen = 0u;
        for (uint32_t b0 = 0u; b0 < nb; b0 += 256u) {
            const uint32_t b = b0 + tid;
            const bool valid = b < nb;
            uint32_t key = 0u;
            if (valid) key = cache_blocks ? keys[b] : block_key_from_scores(score, n, bs, b, last);
            const bool tie = valid && (key == thr);
            const uint64_t bt = __ballot(tie);
            const uint32_t before = (uint32_t)__popcll(bt & ((1ull << lane) - 1ull));
            if (lane == 0u) hist[wave] = (uint32_t)__popcll(bt);
            __syncthreads();
            uint32_t off = 0u, total = 0u;
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (w < wave) off += hist[w];
                total += hist[w];
            }
            __syncthreads();
            if (valid) {
                bool keep = (key > thr) || (tie && (tie_seen + off + before < rem));
                if (key == kFastMiscNegInfKey) keep = false;
                const uint32_t lo = b * bs;
                if (bs == 8u && lo + 8u <= n) {
                    *reinterpret_cast<uint64_t*>(cand_mask + lo) =
                        keep ? 0x0101010101010101ull : 0ull;
                } else {
                    for (uint32_t i = 0u; i < bs; ++i) {
                        const uint32_t pt = lo + i;
                        if (pt < n) cand_mask[pt] = keep ? 1u : 0u;
                    }
                }
            }
            tie_seen += total;
            __syncthreads();
        }
    }

    if (n == 0u) {
        for (uint32_t j = tid; j < 512u; j += 256u) sel[j] = -1;
        return;
    }

    const bool cache_keys = n <= kFastMiscKeyCap;
    if (cache_keys) {
        for (uint32_t t = tid; t < n; t += 256u) keys[t] = vj_csa::float_key(score[t]);
        if ((flags & 2u) && cand_mask) {
            for (uint32_t t = tid; t < n; t += 256u)
                if (!cand_mask[t]) keys[t] = kFastMiscNegInfKey;
        }
    }

    const uint32_t kth = n < 512u ? n : 512u;
    uint32_t prefix = 0u, remaining = kth;
    for (int pass = 3; pass >= 0; --pass) {
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t sh = (uint32_t)pass * 8u;
        if (cache_keys) {
            for (uint32_t t = tid; t < n; t += 256u) {
                const uint32_t key = keys[t];
                const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
                if (match) atomicAdd(&hist[(key >> sh) & 255u], 1u);
            }
        } else {
            for (uint32_t t = tid; t < n; t += 256u) {
                float f = score[t];
                if ((flags & 2u) && cand_mask && !cand_mask[t]) f = vj_csa::neg_inf_f();
                const uint32_t key = vj_csa::float_key(f);
                const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
                if (match) atomicAdd(&hist[(key >> sh) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid < 64u) {
            const uint32_t g = hist[4u * tid] + hist[4u * tid + 1u] + hist[4u * tid + 2u] + hist[4u * tid + 3u];
            uint32_t p = g;
#pragma unroll
            for (uint32_t off = 1u; off < 64u; off <<= 1) {
                const uint32_t v = __shfl_up(p, static_cast<int>(off), 64);
                if (tid >= off) p += v;
            }
            const uint32_t total = __shfl(p, 63, 64);
            const uint32_t target = total - remaining;
            const uint32_t prev = p - g;
            if (p > target && prev <= target) {
                uint32_t acc = prev;
                uint32_t d = 4u * tid;
                for (uint32_t i = 0u; i < 4u; ++i) {
                    acc += hist[4u * tid + i];
                    if (acc > target) { d = 4u * tid + i; break; }
                }
                shv[0] = d;
                shv[1] = acc - target;
            }
        }
        __syncthreads();
        prefix = (prefix << 8) | shv[0];
        remaining = shv[1];
    }
    const uint32_t thr = prefix;
    const uint32_t rem = remaining;
    uint32_t tie_seen = 0u, list_cnt = 0u;
    for (uint32_t c0 = 0u; c0 < n; c0 += 256u) {
        const uint32_t t = c0 + tid;
        const bool valid = t < n;
        uint32_t key = 0u;
        if (valid) {
            if (cache_keys) {
                key = keys[t];
            } else {
                float f = score[t];
                if ((flags & 2u) && cand_mask && !cand_mask[t]) f = vj_csa::neg_inf_f();
                key = vj_csa::float_key(f);
            }
        }
        const bool tie = valid && (key == thr);
        const uint64_t bt = __ballot(tie);
        const uint32_t before_t = (uint32_t)__popcll(bt & ((1ull << lane) - 1ull));
        if (lane == 0u) hist[wave] = (uint32_t)__popcll(bt);
        __syncthreads();
        uint32_t off_t = 0u, total_t = 0u;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (w < wave) off_t += hist[w];
            total_t += hist[w];
        }
        __syncthreads();
        const bool take = valid && ((key > thr) || (tie && (tie_seen + off_t + before_t < rem)));
        const uint64_t bs = __ballot(take);
        const uint32_t before_s = (uint32_t)__popcll(bs & ((1ull << lane) - 1ull));
        if (lane == 0u) hist[wave] = (uint32_t)__popcll(bs);
        __syncthreads();
        uint32_t off_s = 0u, total_s = 0u;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (w < wave) off_s += hist[w];
            total_s += hist[w];
        }
        if (take) {
            const uint32_t pos = list_cnt + off_s + before_s;
            if (pos < 512u) slist[pos] = (int32_t)t;
        }
        list_cnt += total_s;
        tie_seen += total_t;
        __syncthreads();
    }
    for (uint32_t j = tid; j < 512u; j += 256u) sel[j] = (j < list_cnt) ? slist[j] : -1;
}

#endif
#undef VJ_IDX_BODY
#if VJ_DS41_CSA_PART == 7 && !defined(VJ_DS41_CSA_SLOT_BUILD)
// These VAs are all global buffers. Preserve that provenance through the
// inlined scalar helpers so gfx906 uses global rather than flat operations.
template<class T> __device__ __forceinline__ T* idx_ptr(uint64_t va) {
    using Global = T __attribute__((address_space(1)))*;
    return (T*)reinterpret_cast<Global>(va);
}
#ifndef VJ_VERIFY_TREE
#ifdef VJ_MACRO_SELECT
#define vj_ds41_idx_select_fast_m vj_verify_macro_select
#else
#ifdef VJ_VERIFY_M12
#define vj_ds41_idx_score_m vj_ds41_idx_score_m12
#define vj_ds41_fp4_row_fast_m vj_ds41_fp4_row_fast_m12
#define vj_ds41_idx_select_fast_m vj_ds41_idx_select_fast_m12
extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_pool_m12(vjidx::PoolArgs p) {
    const auto& a = p.rows;
#else
extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_pool_m(vjidx::Args a) {
#endif
    // Ratio-r completion consumes earlier slots. Keep that loop in one WG;
    // ratio one has no state and uses a full Y grid.
    for (unsigned m = blockIdx.y; m < a.param[0]; m += gridDim.y) {
#ifdef VJ_VERIFY_M12
        if (p.undo && a.pos0 + m >= a.param[1]) {
            auto* dst = idx_ptr<uint32_t>(p.saved(m));
            const auto* src = idx_ptr<uint32_t>(p.live(m));
            for (unsigned i = threadIdx.x; i < 2 * a.param[2]; i += 256) dst[i] = src[i];
            __syncthreads();
        }
#endif
        vj_ds41_pool(idx_ptr<float>(a.row(0,m)), idx_ptr<float>(a.row(1,m)),
                     idx_ptr<float>(a.base[2]), idx_ptr<float>(a.base[3]),
                     idx_ptr<float>(a.row(4,m)), a.pos0+m, a.param[1], a.param[2], __uint_as_float(a.param[3]));
        __syncthreads();
    }
}
extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_idx_score_m(vjidx::Args a) {
    const unsigned m = blockIdx.y;
    vj_ds41_idx_score(idx_ptr<float>(a.row(0,m)), idx_ptr<float>(a.base[1]),
                       idx_ptr<float>(a.row(2,m)), idx_ptr<float>(a.row(3,m)),
                       a.visible(m), a.param[1], a.param[2]);
    __builtin_amdgcn_s_waitcnt(0);
}
extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_fp4_row_fast_m(vjidx::Args a) {
    const unsigned m = blockIdx.y;
    if (!a.publish(m,gridDim.y)) return;
    vj_ds41_fp4_row_fast(idx_ptr<float>(a.row(0,m)), idx_ptr<uint8_t>(a.destination(m)),
                         a.param[0], a.param[1], a.param[2], a.param[3]);
    __builtin_amdgcn_s_waitcnt(0);
}
#endif // !VJ_MACRO_SELECT
extern "C" __global__ __launch_bounds__(256) void vj_ds41_idx_select_fast_m(vjidx::Args a) {
    const unsigned m = blockIdx.y;
    vj_ds41_idx_select_fast(idx_ptr<float>(a.row(0,m)), idx_ptr<int32_t>(a.row(1,m)),
                             idx_ptr<uint8_t>(a.row(2,m)), a.visible(m), a.param[1], a.param[2], a.param[3]);
    __builtin_amdgcn_s_waitcnt(0);
}
#else  // VJ_VERIFY_TREE: tree twins of the batched compressor/indexer plus the winning-path commit
#include "vj_ds41_verify_tree_idx.hiph"
#endif
#endif
#endif  // VJ_CSA_WANT_CORE or batched indexer

#if VJ_CSA_WANT_ATTN || VJ_DS41_CSA_PART == 3 || VJ_CSA_WANT_VERIFY
// ---------------------------------------------------------------------------------------------------------------
// 6. csa_attn: work-groups of 256 threads (4 waves), 4.1 KiB LDS (transposed q rows reused as the two merge
//    planes and the BF16 staging strip). Grid = heads * wph, wph = 1 (64 WGs) or 1..4 (split-KV, default wph=4;
//    workspace = vjmla_abi::kSplitWsBytes passed in a.os); per-token grid is 64 WGs for pos < 128.
//    Exact CSA attention math: window rows t<128 resolve (pos+1+t)%128, compressed rows t=128+j resolve
//    sel[j] < (pos+1)/ratio capped to min(n_sel, cmp_visible), sinks in the denominator only, softmax scale,
//    BF16 output with inverse RoPE.
// ---------------------------------------------------------------------------------------------------------------
namespace {

typedef __attribute__((address_space(1))) const uint32_t csa_gcu32;
typedef __attribute__((address_space(1))) const uint64_t csa_gcu64;
typedef __attribute__((address_space(1))) const int32_t csa_gci32;

// E4M3 -> fp32 value * 2^-8 via the exact fp16 bit layout (one v_cvt_f32_f16;
// 0x7f / 0xff keep the NaN result of e4m3_dec). Used for the compressed block scales and to
// initialise the 256-entry window decode LUT.
__device__ __forceinline__ float csa_e4m3_scaled8(uint32_t c) {
    const float v = __half2float(__ushort_as_half(static_cast<uint16_t>(vjmla::e4m3_f16bits(c))));
    return ((c & 0x7fu) == 0x7fu) ? vj_csa::nan_f() : v;
}

// Hardware exponential (2-4 cycles) with an explicit far-underflow clamp so the initial
// m = -1e30 sentinel never feeds an extreme negative into v_exp_f32. NaN passes through.
__device__ __forceinline__ float csa_exp_le0(float x) {
    return (x < -87.0f) ? 0.0f : __expf(x);
}

// Both row formats decode through shared LDS fp32 LUTs initialised once per workgroup from the
// exact vj_csa primitives (window: 256-entry E4M3 table; compressed: 16-entry E2M1 table whose
// entries occupy banks 0..15 with no conflicts). This replaces the per-element branchy NaN /
// exponent decode (~25 instructions per element) with index + ds_read + mul.
__device__ __forceinline__ void csa_load_row8(csa_gcu8* row, bool iswin, uint32_t lane,
                                              const float* e4lut, const float* e2lut, float kv[8]) {
    if (iswin) {
        const uint32_t d0 = lane * 8u;
        const uint64_t ww = *reinterpret_cast<const csa_gcu64*>(row + d0);
        const uint32_t w0 = static_cast<uint32_t>(ww);
        const uint32_t w1 = static_cast<uint32_t>(ww >> 32u);
        const float bs = vj_csa::e8m0_dec((uint8_t)row[512u + (lane >> 2u)]) * 256.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            kv[i] = e4lut[(w0 >> (8u * i)) & 0xffu] * bs;
            kv[4u + i] = e4lut[(w1 >> (8u * i)) & 0xffu] * bs;
        }
    } else {
        const uint32_t w = *reinterpret_cast<const csa_gcu32*>(row + lane * 4u);
        const float bs = csa_e4m3_scaled8((uint8_t)row[256u + (lane >> 1u)]) * 256.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i)
            kv[i] = e2lut[(w >> (4u * i)) & 0x0fu] * bs;
    }
}

// The verify window scale LUT removes the zero/NaN decode temporaries from
// the hot loop without changing the exact UE8M0 scale or the eight values.
__device__ __forceinline__ void csa_load_window8_verify(csa_gcu8* row, uint32_t lane,
                                                      const float* lut, const float* scale, float kv[8]) {
    const uint64_t words = *reinterpret_cast<csa_gcu64*>(row + lane * 8u);
    const float bs = scale[row[512u + (lane >> 2u)]];
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        kv[i] = lut[(uint32_t(words) >> (8u * i)) & 255u] * bs;
        kv[4u + i] = lut[(uint32_t(words >> 32u) >> (8u * i)) & 255u] * bs;
    }
}

#if VJ_CSA_WANT_ATTN
__device__ __forceinline__ void csa_split_barrier(uint64_t hbar, uint32_t wph, uint64_t status_va) {
    if (threadIdx.x == 0u) {
        __threadfence();
        const uint32_t old_sense = vjmla::ld_glc_slc(hbar + 64ull);
        using LGPU32 = uint32_t __attribute__((address_space(1)))*;
        LGPU32 cnt = reinterpret_cast<LGPU32>(hbar);
        const uint32_t arrived = __atomic_fetch_add(cnt, 1u, __ATOMIC_RELAXED) + 1u;
        if (arrived == wph) {
            vjmla::st_glc_slc(hbar, 0u);
            vjmla::drain_all();
            __threadfence();
            vjmla::st_glc_slc(hbar + 64ull, old_sense ^ 1u);
        } else {
            const uint64_t t0 = static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
            for (uint32_t spin = 0u;; ++spin) {
                if (vjmla::ld_glc_slc(hbar + 64ull) != old_sense) break;
                if ((static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime()) - t0) >= 200000000ull) {
                    if (status_va) vjmla::st_glc_slc(status_va, 2u);
                    break;
                }
                if (spin >= 32u) __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    vjmla::drain_all();
    __syncthreads();
}

}  // namespace

#ifdef VJ_IQ_CSA_F32
union IqCsaScratch {
    struct { float smem[1296],wm[4],wl[4],alpha[4],mx,den; } old;
    struct {
        uint32_t values[4][256];
        float lut[256],fp4[16],scores[4],alpha[4],den;
        unsigned valid[4],last;
    } split;
};
static_assert(sizeof(IqCsaScratch)==5240);
__device__ __forceinline__ void csa_attn_body(vjds41spec::MlaLatentArgs a,IqCsaScratch& scratch) {
    auto& [smem,wm,wl,salpha,sm,sden]=scratch.old;
#else
__device__ __forceinline__ void csa_attn_body(vjds41spec::MlaLatentArgs a) {
    __shared__ float smem[1296];
    __shared__ float wm[4],wl[4],salpha[4],sm,sden;
#endif
    // 5.1 KiB shared: smem[0..511] = transposed q rows, smem[512..1023] = staged selection indices,
    // smem[1024..1279] = 256-entry E4M3 LUT, smem[1280..1295] = 16-entry E2M1 LUT. After the KV loop
    // the lower 1024 floats are reused as the two-wave merge planes and final BF16 output staging strip.

    uint32_t cmp_visible = 0u;
    bool ok = csa_validate_args(a, &cmp_visible);
    const uint32_t head0 = csa_head0(a);
    const uint32_t local_heads = csa_local_heads(a);
    uint32_t wph = 1u;
#ifndef VJ_IQ_CSA_F32
    if (ok) {
        if ((gridDim.x % local_heads) != 0u) ok = false;
        else {
            wph = gridDim.x / local_heads;
            if (wph == 0u || wph > 4u) ok = false;
            else if (wph > 1u && (!(a.flags & 1u) || !a.os)) ok = false;
        }
    }
#else
    // Compact rank-local FP32 context, one group/head, inverse RoPE on host.
    ok = ok && blockIdx.x < local_heads && a.flags == 1u;
#endif
    if (!ok) {
        if (a.status && blockIdx.x == 0u && threadIdx.x == 0u)
            *((csa_gu32*)(uintptr_t)a.status) = 1u;
        return;
    }
    const uint32_t local_head = blockIdx.x / wph;
    const uint32_t head = head0 + local_head;
    const uint32_t sp = blockIdx.x % wph;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6u);  // wave-uniform -> scalar row math
    const uint32_t lane = tid & 63u;

    // VJ_DS41_SHARD_ATTN_TP3: zero the foreign head rows of the full [64][512] output layout before the local head
    // computation so wo_a reads an exact partial activation. Every foreign head h maps to one local_head r = h % lh.
    if (sp == 0u && (a.flags & 1u) && (local_heads != a.heads || head0 != 0u)) {
        csa_gu16* ob0 = (csa_gu16*)(uintptr_t)a.oq;
        for (uint32_t h = local_head; h < a.heads; h += local_heads) {
            if (h >= head0 && h < head0 + local_heads) continue;
            for (uint32_t d = tid; d < 512u; d += 256u) ob0[(size_t)h * 512u + d] = 0u;
        }
    }

    // Exact active span: window rows occupy t in [128-win_n, 128), compressed rows [128, 128+cmp_n).
    // idx_select emits its ascending selection in the first min(n_sel, cmp_visible) slots (rest -1), so the
    // compressed span is capped by cmp_visible: a small pos never scans 512 empty selection slots.
    const uint32_t win_n = (a.pos < 127u) ? (a.pos + 1u) : 128u;
    const uint32_t cmp_n = (cmp_visible > 0u) ? (a.n_sel < cmp_visible ? a.n_sel : cmp_visible) : 0u;
    const uint32_t active_lo = 128u - win_n;
    const uint32_t active_hi = 128u + cmp_n;
    const uint32_t total_active = active_hi - active_lo;
    // Small active span: split-KV's cross-WG barrier + workspace round-trip costs more than the
    // parallelism saves, and non-zero splits would only repeat the q load and exit. Let sp 0
    // attend the whole span directly (zero barrier / workspace traffic; identical math).
    constexpr uint32_t kCsaNoSplitSpan = 64u;
    const bool fast = (wph > 1u && total_active <= kCsaNoSplitSpan);
    if (fast && sp != 0u) return;
    const bool split_mode = (wph > 1u && !fast);
    uint32_t lo = active_lo;
    uint32_t hi = active_hi;
    if (split_mode) {
        lo = active_lo + static_cast<uint32_t>((static_cast<uint64_t>(total_active) * sp) / wph);
        hi = active_lo + static_cast<uint32_t>((static_cast<uint64_t>(total_active) * (sp + 1u)) / wph);
    }
    const uint64_t ws_va = split_mode ? a.os : 0ull;
    const uint64_t slot_base = ws_va + static_cast<uint64_t>(head) * static_cast<uint64_t>(wph) * vjmla_abi::kSlotBytes;
    const uint64_t hbar = ws_va + vjmla_abi::kSplitDataBytes + static_cast<uint64_t>(head) * vjmla_abi::kBarLineBytes;

    csa_gcf32* qh = (csa_gcf32*)(uintptr_t)a.qh;
    csa_gcf32* sink = (csa_gcf32*)(uintptr_t)a.sink;
    csa_gcf32* rope = (csa_gcf32*)(uintptr_t)a.rope;

    // Coalesced q load, stored transposed as qlt[k][lane] = q[8*lane + k] so the hot-loop reads
    // qlt[k*64 + lane] are bank-conflict-free across the 64 lanes. The inactive upper half of smem
    // stages the compressed selection indices and the E4M3 / E2M1 decode LUTs.
    float* qlt = smem;
    int32_t* sel_s = reinterpret_cast<int32_t*>(smem + 512u);
    float* e4lut = smem + 1024u;
    float* e2lut = smem + 1280u;
    {
        const uint32_t idx = (tid & 7u) * 64u + (tid >> 3u);
        qlt[idx] = qh[(size_t)local_head * 512u + tid];
        qlt[idx + 32u] = qh[(size_t)local_head * 512u + tid + 256u];
        csa_gci32* selg = (csa_gci32*)(uintptr_t)a.sel;
        for (uint32_t j = tid; j < cmp_n; j += 256u) sel_s[j] = selg[j];
        e4lut[tid] = csa_e4m3_scaled8(tid);
        if (tid < 16u) e2lut[tid] = vj_csa::e2m1_dec(tid);
    }
    __syncthreads();
    float qreg[8];
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) qreg[k] = qlt[k * 64u + lane];

    // ---- Single-pass FlashDecoding online softmax: wave w owns rows t % 4 == w in increasing t order.
    // Each KV row is decoded once; per wave we keep running max m, denominator l and acc[8] per lane.
    float m = -1e30f;
    float l = 0.0f;
    float acc[8];
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) acc[k] = 0.0f;
    const uint32_t d0 = lane * 8u;
    for (uint32_t t = lo + ((wave - lo) & 3u); t < hi; t += 4u) {
        csa_gcu8* row = nullptr;
        bool iswin = false;
        if (t < 128u) {
            const uint32_t slot = (a.pos + 1u + t) & 127u;
            row = (csa_gcu8*)(uintptr_t)a.win + (size_t)slot * (size_t)a.win_stride;
            iswin = true;
        } else {
            const uint32_t j = t - 128u;
            const int32_t idx = __builtin_amdgcn_readfirstlane(sel_s[j]);
            if (idx < 0 || (uint32_t)idx >= cmp_visible) continue;
            row = (csa_gcu8*)(uintptr_t)a.cmp + (size_t)(uint32_t)idx * (size_t)a.cmp_stride;
        }
        float kv[8];
        csa_load_row8(row, iswin, lane, e4lut, e2lut, kv);
        float dot = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) dot += qreg[k] * kv[k];
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (uint32_t k = 4u; k < 8u; ++k) dot += qreg[k] * kv[k];
        dot = vjmla::wave_sum64(dot);
        const float s = dot * a.softmax_scale;
        if (s > m) {
            const float alpha = csa_exp_le0(m - s);
            l = l * alpha + 1.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) acc[k] = acc[k] * alpha + kv[k];
            m = s;
        } else {
            const float w = csa_exp_le0(s - m);
            l += w;
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) acc[k] += w * kv[k];
        }
    }
    if (lane == 0u) {
        wm[wave] = m;
        wl[wave] = l;
    }
    __syncthreads();

    // Reduce the four waves into a local (m_local, l_local, acc_local[d]).
    if (tid == 0u) {
        float ml = wm[0];
        if (wm[1] > ml) ml = wm[1];
        if (wm[2] > ml) ml = wm[2];
        if (wm[3] > ml) ml = wm[3];
        if (ml < -1e30f) ml = -1e30f;
#ifdef VJ_IQ_CSA_F32
        if (sink[head] > ml) ml = sink[head];
#endif
        float ll = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            const float al = csa_exp_le0(wm[w] - ml);
            salpha[w] = al;
            ll += wl[w] * al;
        }
        sm = ml;
        sden = split_mode ? ll : (ll + csa_exp_le0(sink[head] - ml));
    }
    __syncthreads();
    const float m_local = sm;

    // Reuse the qlt storage as two merge planes: wave 0/2 initialise p0/p1, then wave 1/3 add.
    float* p0 = smem;
    float* p1 = smem + 512u;
    if (wave == 0u || wave == 2u) {
        const float al = salpha[wave];
        float* dst = (wave == 0u) ? p0 : p1;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) dst[d0 + k] = acc[k] * al;
    }
    __syncthreads();
    if (wave == 1u || wave == 3u) {
        const float al = salpha[wave];
        float* dst = (wave == 1u) ? p0 : p1;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) dst[d0 + k] += acc[k] * al;
    }
    __syncthreads();

#ifdef VJ_IQ_CSA_F32
    auto* out = (float __attribute__((address_space(1))) *)(uintptr_t)a.oq;
    for (uint32_t d = tid; d < 512u; d += 256u)
        out[(size_t)head * 512u + d] = (p0[d] + p1[d]) / sden;
#else
    if (!split_mode) {
        const float den = sden;
        for (uint32_t d = tid; d < 512u; d += 256u) p0[d] = vj_csa::bf16_round((p0[d] + p1[d]) / den);
    } else {
        const uint64_t slot = slot_base + static_cast<uint64_t>(sp) * vjmla_abi::kSlotBytes;
        for (uint32_t d = tid; d < 512u; d += 256u)
            vjmla::st_glc_slc(slot + static_cast<uint64_t>(d) * 4ull, vj_csa::f2u(p0[d] + p1[d]));
        if (tid == 0u) {
            vjmla::st_glc_slc(slot + 2048ull, vj_csa::f2u(m_local));
            vjmla::st_glc_slc(slot + 2052ull, vj_csa::f2u(sden));
        }
        vjmla::drain_all();
        __syncthreads();
        csa_split_barrier(hbar, wph, a.status);
        if (sp != 0u) return;
        __threadfence_system();
        if (tid == 0u) {
            float mg = -1e30f;
            for (uint32_t s = 0u; s < wph; ++s) {
                const float v = vj_csa::u2f(vjmla::ld_glc_slc(
                    slot_base + static_cast<uint64_t>(s) * vjmla_abi::kSlotBytes + 2048ull));
                wm[s] = v;
                if (v > mg) mg = v;
            }
            if (mg < -1e30f) mg = -1e30f;
            float dt = 0.0f;
            for (uint32_t s = 0u; s < wph; ++s) {
                const float lsv = vj_csa::u2f(vjmla::ld_glc_slc(
                    slot_base + static_cast<uint64_t>(s) * vjmla_abi::kSlotBytes + 2052ull));
                const float al = csa_exp_le0(wm[s] - mg);
                salpha[s] = al;
                dt += lsv * al;
            }
            dt += csa_exp_le0(sink[head] - mg);
            sm = mg;
            sden = dt;
        }
        __syncthreads();
        const float den = sden;
        for (uint32_t d = tid; d < 512u; d += 256u) {
            float sum = 0.0f;
            for (uint32_t s = 0u; s < wph; ++s) {
                const float v = vj_csa::u2f(vjmla::ld_glc_slc(
                    slot_base + static_cast<uint64_t>(s) * vjmla_abi::kSlotBytes + static_cast<uint64_t>(d) * 4ull));
                sum += v * salpha[s];
            }
            p0[d] = vj_csa::bf16_round(sum / den);
        }
    }
    __syncthreads();

    if (tid < 32u) {
        const uint32_t pair = tid;
        const uint32_t d = 512u - 64u + 2u * pair;
        const float angle = (float)a.pos * rope[pair];
        float s, c;
        vj_csa::sincosf_local(angle, &s, &c);
        float o0, o1;
        vj_csa::rope_pair(p0[d], p0[d + 1u], c, s, -1, &o0, &o1);
        p0[d] = vj_csa::bf16_round(o0);
        p0[d + 1u] = vj_csa::bf16_round(o1);
    }
    __syncthreads();

    if (a.flags & 1u) {
        csa_gu16* ob = (csa_gu16*)(uintptr_t)a.oq;
        for (uint32_t d = tid; d < 512u; d += 256u) ob[(size_t)head * 512u + d] = vj_csa::f32_to_bf16(p0[d]);
    } else {
        csa_gu8* oq = (csa_gu8*)(uintptr_t)a.oq;
        csa_gu8* os = (csa_gu8*)(uintptr_t)a.os;
        if (tid < 16u) {
            const uint32_t g = tid;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                const float av = vj_csa::absf(p0[g * 32u + i]);
                if (av > amax) amax = av;
            }
            if (amax < 1e-4f) amax = 1e-4f;
            float s;
            const uint8_t sb = vj_csa::e8m0_ceil_byte(amax * (1.0f / 448.0f), &s);
            for (uint32_t i = 0u; i < 32u; ++i) {
                float t = p0[g * 32u + i] / s;
                if (t > 448.0f) t = 448.0f;
                if (t < -448.0f) t = -448.0f;
                oq[(size_t)head * 512u + g * 32u + i] = vj_csa::e4m3_enc(t);
            }
            os[(size_t)head * 16u + g] = sb;
        }
    }
#endif
}

#ifdef VJ_IQ_CSA_F32
#include "vj_ds41_iq1m_csa_planes.hiph"
extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_iq1m_csa_f32(vjds41spec::MlaLatentArgs a) {
    // Uniform mutually exclusive layouts. No change to LDS or kernargs.
    __shared__ IqCsaScratch scratch;
    if (a.os) iq_csa_planes(a,scratch);
    else csa_attn_body(a,scratch);
}
#elif !defined(VJ_DS41_CSA_SLOT_BUILD)
extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_csa_attn(vjds41spec::MlaLatentArgs a) {
    csa_attn_body(a);
    vjmla::drain_all();
}
#endif

#else
}  // namespace
#endif  // VJ_CSA_WANT_ATTN
#if VJ_CSA_WANT_VERIFY
#include "vj_ds41_verify_csa_attn_m.hiph"
#elif !VJ_CSA_WANT_ATTN && !defined(VJ_SOL_CSA)
#include "vj_ds41_csa_attn_ultra.hiph"
#endif
#endif  // CSA attention objects

#else  // VJ_DS41_CSA_CPU_EMU: sequential replay using the exact shared primitives

extern "C" int vj_ds41_cpu_rope_tail(float* x, uint32_t rows, uint32_t dim, uint32_t pos,
                                     const float* table, int32_t sign) {
    if (dim < 64u) return 1;
    for (uint32_t r = 0u; r < rows; ++r) vj_csa::rope_tail_row(x + (size_t)r * dim, dim, pos, table, sign);
    return 0;
}

// Offline mirror of vj_ds41_rope_tail_multi's global-index -> task mapping (grid covers total pairs in one pass).
extern "C" int vj_ds41_cpu_rope_tail_multi(const vjds41spec::RopeMultiArgs& a) {
    const uint32_t n = a.n < vjds41spec::kRopeMultiMax ? a.n : vjds41spec::kRopeMultiMax;
    uint32_t total = 0u;
    for (uint32_t t = 0u; t < n; ++t)
        if (a.dim[t] >= 64u) total += a.rows[t] * 32u;
    for (uint32_t g = 0u; g < total; ++g) {
        uint32_t t = 0u, off = 0u;
        for (; t < n; ++t) {
            const uint32_t cnt = a.dim[t] >= 64u ? a.rows[t] * 32u : 0u;
            if (g < off + cnt) break;
            off += cnt;
        }
        if (t >= n) continue;
        const uint32_t local = g - off;
        const uint32_t r = local >> 5;
        const uint32_t pair = local & 31u;
        const uint32_t dim = a.dim[t];
        const size_t at = (size_t)r * dim + (dim - 64u) + 2u * pair;
        float* x = (float*)(uintptr_t)a.x[t];
        const float* table = (const float*)(uintptr_t)a.table[t];
        const float angle = (float)a.pos[t] * table[pair];
        const float s0 = sinf(angle), c0 = cosf(angle);
        const float s = a.sign[t] < 0 ? -s0 : s0;
        const float x0 = x[at], x1 = x[at + 1u];
        x[at] = x0 * c0 - x1 * s;
        x[at + 1u] = x0 * s + x1 * c0;
    }
    return 0;
}

// Offline mirror of vj_ds41_rope_ring_fused: rotate every non-ring task and the ring task's rows in place, then
// write the ring / chunk rows with the same bf16 cast, block scale and E4M3 encoding as vj_ds41_ring_fuse.
extern "C" int vj_ds41_cpu_rope_ring_fused(const vjds41spec::RopeRingFusedArgs& a) {
    const uint32_t n = a.rope.n < vjds41spec::kRopeMultiMax ? a.rope.n : vjds41spec::kRopeMultiMax;
    if (n == 0u || a.ring_task >= n || !a.m || a.D < 64u || (a.D & 31u)) return 1;
    const uint32_t ring_task = a.ring_task;
    if (!a.ring_dst || !a.rope.x[ring_task] || !a.rope.table[ring_task]) return 1;
    if (a.rope.rows[ring_task] != a.m || a.rope.dim[ring_task] != a.D) return 1;
    for (uint32_t t = 0u; t < n; ++t) {
        if (a.rope.dim[t] < 64u) continue;
        float* x = (float*)(uintptr_t)a.rope.x[t];
        const float* table = (const float*)(uintptr_t)a.rope.table[t];
        for (uint32_t r = 0u; r < a.rope.rows[t]; ++r)
            vj_csa::rope_tail_row(x + (size_t)r * a.rope.dim[t], a.rope.dim[t], a.rope.pos[t], table, a.rope.sign[t]);
    }
    const float* src = (const float*)(uintptr_t)a.rope.x[ring_task];
    uint8_t* dst = (uint8_t*)(uintptr_t)a.ring_dst;
    const uint32_t nb = a.D >> 5;
    const uint32_t end_pos = a.start_pos + a.m;
    for (uint32_t t = 0u; t < a.m; ++t) {
        const uint32_t pos = a.start_pos + t;
        if (a.ring_slots && end_pos > a.ring_slots && pos < end_pos - a.ring_slots) continue;
        const uint32_t slot = a.ring_slots ? pos % a.ring_slots : t;
        for (uint32_t b = 0u; b < nb; ++b) {
            float v[32];
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                v[i] = vj_csa::bf16_to_f32(vj_csa::f32_to_bf16(src[(size_t)t * a.D + b * 32u + i]));
                const float av = vj_csa::absf(v[i]);
                amax = av > amax ? av : amax;
            }
            amax = amax > 1e-4f ? amax : 1e-4f;
            const uint32_t sb32 = vj_csa::f2u(amax * (1.0f / 448.0f));
            const int ce = (int)((sb32 >> 23) & 0xffu) - 127 + ((sb32 & 0x7fffffu) != 0u ? 1 : 0);
            const float sc = vj_csa::pow2i(ce), inv_sc = vj_csa::pow2i(-ce);
            if (a.fmt == 0u) {
                uint16_t* d = (uint16_t*)(dst + (size_t)slot * a.D * 2u) + b * 32u;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    float q = v[j] * inv_sc;
                    q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
                    d[j] = vj_csa::f32_to_bf16(vj_csa::e4m3_rne_ring(q) * sc);
                }
            } else {
                uint8_t* row = dst + (size_t)slot * (a.D + nb);
                for (uint32_t j = 0u; j < 32u; ++j) {
                    float q = v[j] * inv_sc;
                    q = q > 448.0f ? 448.0f : (q < -448.0f ? -448.0f : q);
                    row[b * 32u + j] = vj_csa::e4m3_code_ring(vj_csa::e4m3_rne_ring(q));
                }
                row[a.D + b] = (uint8_t)(ce + 127);
            }
        }
    }
    return 0;
}

extern "C" void vj_ds41_cpu_fp4_row(const float* src, void* dst, uint32_t rows, uint32_t dim,
                                    uint32_t mode, uint32_t dst_stride) {
    if (mode == 0u) {
        if (dim == 0u || (dim & 31u)) return;
        float* out = (float*)dst;
        for (uint32_t r = 0u; r < rows; ++r)
            vj_csa::fp4_e8m0_row(src + (size_t)r * dim, out + (size_t)r * dim, dim);
        return;
    }
    if (mode == 1u) {
        if (dim == 0u || (dim & 15u)) return;
        const uint32_t row_bytes = (dim >> 1) + (dim >> 4);
        const uint32_t stride = dst_stride ? dst_stride : row_bytes;
        for (uint32_t r = 0u; r < rows; ++r)
            vj_csa::fp4_e4m3_pack_row(src + (size_t)r * dim, (uint8_t*)dst + (size_t)r * stride, dim);
        return;
    }
    if (mode == 2u) {  // VJ_DS41_IKEY_MXFP4 packed ikey row
        if (dim == 0u || (dim & 31u)) return;
        const uint32_t stride = dst_stride ? dst_stride : vj_csa::ikey_mx4_row_bytes(dim);
        for (uint32_t r = 0u; r < rows; ++r)
            vj_csa::ikey_mx4_pack_row(src + (size_t)r * dim, (uint8_t*)dst + (size_t)r * stride, dim);
    }
}

extern "C" void vj_ds41_cpu_pool(const float* value, const float* gate, const float* norm_w, float* pool,
                                 float* lat, uint32_t pos, uint32_t ratio, uint32_t dim, float eps) {
    if (ratio == 0u || dim == 0u) return;
    if (ratio == 1u) {
        float acc = 0.0f;
        for (uint32_t d = 0u; d < dim; ++d) acc += value[d] * value[d];
        const float rstd = vj_csa::rsqrtf_local(acc / (float)dim + eps);
        for (uint32_t d = 0u; d < dim; ++d) lat[d] = value[d] * rstd * norm_w[d];
        return;
    }
    const uint32_t slot = pos % ratio;
    const size_t base = (size_t)slot * 2u * dim;
    for (uint32_t d = 0u; d < dim; ++d) {
        pool[base + d] = value[d];
        pool[base + dim + d] = gate[d];
    }
    if (((pos + 1u) % ratio) != 0u) return;
    float acc = 0.0f;
    for (uint32_t d = 0u; d < dim; ++d) {
        float mg = pool[dim + d];
        for (uint32_t s = 1u; s < ratio; ++s) {
            const float g = pool[(size_t)s * 2u * dim + dim + d];
            if (g > mg) mg = g;
        }
        float den = 0.0f;
        for (uint32_t s = 0u; s < ratio; ++s)
            den += expf(pool[(size_t)s * 2u * dim + dim + d] - mg);
        float pv = 0.0f;
        for (uint32_t s = 0u; s < ratio; ++s) {
            const float g = pool[(size_t)s * 2u * dim + dim + d];
            const float v = pool[(size_t)s * 2u * dim + d];
            pv += (expf(g - mg) / den) * v;
        }
        lat[d] = pv;
        acc += pv * pv;
    }
    const float rstd = vj_csa::rsqrtf_local(acc / (float)dim + eps);
    for (uint32_t d = 0u; d < dim; ++d) lat[d] = lat[d] * rstd * norm_w[d];
}

extern "C" void vj_ds41_cpu_idx_score(const float* iq, const float* ikey, const float* iw, float* score,
                                      uint32_t n, uint32_t heads, uint32_t dim) {
    if (dim == 0u || heads == 0u) return;
    const float factor = 1.0f / sqrtf((float)dim * (float)heads);
    for (uint32_t t = 0u; t < n; ++t) {
        float s = 0.0f;
        for (uint32_t h = 0u; h < heads; ++h) {
            float dot = 0.0f;
            const float* q = iq + (size_t)h * dim;
            const float* k = ikey + (size_t)t * dim;
            for (uint32_t d = 0u; d < dim; ++d) dot += q[d] * k[d];
            s += (dot > 0.0f ? dot : 0.0f) * iw[h];
        }
        score[t] = s * factor;
    }
}

// vj_ds41_cpu_idx_score over packed MXFP4 ikey rows (key_fmt = kIkeyFmtMx4): decodes each element with the
// device decode and runs the identical fp32 loop, so the scores equal vj_ds41_cpu_idx_score on the fp32 rows.
extern "C" void vj_ds41_cpu_idx_score_mx4(const float* iq, const uint8_t* ikey, const float* iw, float* score,
                                          uint32_t n, uint32_t heads, uint32_t dim) {
    if (dim == 0u || heads == 0u || (dim & 31u)) return;
    const float factor = 1.0f / sqrtf((float)dim * (float)heads);
    const uint32_t rb = vj_csa::ikey_mx4_row_bytes(dim);
    for (uint32_t t = 0u; t < n; ++t) {
        float s = 0.0f;
        const uint8_t* k = ikey + (size_t)t * rb;
        for (uint32_t h = 0u; h < heads; ++h) {
            float dot = 0.0f;
            const float* q = iq + (size_t)h * dim;
            for (uint32_t d = 0u; d < dim; ++d) dot += q[d] * vj_csa::decode_ikey_mx4_elem(k, d, dim);
            s += (dot > 0.0f ? dot : 0.0f) * iw[h];
        }
        score[t] = s * factor;
    }
}

extern "C" void vj_ds41_cpu_idx_select(const float* score, int32_t* sel, uint8_t* cand_mask,
                                       uint32_t n, uint32_t flags, uint32_t block_size, uint32_t topk_blocks) {
    if ((flags & 1u) && cand_mask && n > 0u) {
        const uint32_t bs = block_size ? block_size : 8u;
        const uint32_t kblocks = topk_blocks ? topk_blocks : 2048u;
        const uint32_t nb = (n + bs - 1u) / bs;
        const uint32_t last = (n - 1u) / bs;
        const uint32_t kb = kblocks < nb ? kblocks : nb;
        uint32_t hist[256];
        uint32_t prefix = 0u, remaining = kb;
        for (int pass = 3; pass >= 0; --pass) {
            for (int i = 0; i < 256; ++i) hist[i] = 0u;
            const uint32_t sh = (uint32_t)pass * 8u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t key = block_key_from_scores(score, n, bs, b, last);
                const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
                if (match) hist[(key >> sh) & 255u] += 1u;
            }
            uint32_t d = 255u, acc = 0u;
            while (true) {
                if (acc + hist[d] >= remaining || d == 0u) break;
                acc += hist[d];
                --d;
            }
            prefix = (prefix << 8) | d;
            remaining -= acc;
        }
        const uint32_t thr = prefix;
        const uint32_t rem = remaining;
        uint32_t tie_seen = 0u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t key = block_key_from_scores(score, n, bs, b, last);
            const bool tie = (key == thr);
            bool keep = (key > thr) || (tie && (tie_seen < rem));
            if (key == 0x007fffffu) keep = false;
            const uint32_t lo = b * bs;
            for (uint32_t i = 0u; i < bs; ++i) {
                const uint32_t pt = lo + i;
                if (pt < n) cand_mask[pt] = keep ? 1u : 0u;
            }
            if (tie) ++tie_seen;
        }
    }
    if (n == 0u) {
        for (uint32_t j = 0u; j < 512u; ++j) sel[j] = -1;
        return;
    }
    const uint32_t kth = n < 512u ? n : 512u;
    uint32_t hist[256];
    uint32_t prefix = 0u, remaining = kth;
    for (int pass = 3; pass >= 0; --pass) {
        for (int i = 0; i < 256; ++i) hist[i] = 0u;
        const uint32_t sh = (uint32_t)pass * 8u;
        for (uint32_t t = 0u; t < n; ++t) {
            float f = score[t];
            if ((flags & 2u) && cand_mask && !cand_mask[t]) f = vj_csa::neg_inf_f();
            const uint32_t key = vj_csa::float_key(f);
            const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
            if (match) hist[(key >> sh) & 255u] += 1u;
        }
        uint32_t d = 255u, acc = 0u;
        while (true) {
            if (acc + hist[d] >= remaining || d == 0u) break;
            acc += hist[d];
            --d;
        }
        prefix = (prefix << 8) | d;
        remaining -= acc;
    }
    const uint32_t thr = prefix;
    const uint32_t rem = remaining;
    uint32_t tie_seen = 0u, list_cnt = 0u;
    for (uint32_t t = 0u; t < n; ++t) {
        float f = score[t];
        if ((flags & 2u) && cand_mask && !cand_mask[t]) f = vj_csa::neg_inf_f();
        const uint32_t key = vj_csa::float_key(f);
        const bool tie = (key == thr);
        const bool take = (key > thr) || (tie && (tie_seen < rem));
        if (take && list_cnt < 512u) sel[list_cnt++] = (int32_t)t;
        if (tie) ++tie_seen;
    }
    for (uint32_t j = list_cnt; j < 512u; ++j) sel[j] = -1;
}

extern "C" void vj_ds41_cpu_fp4_row_fast(const float* src, void* dst, uint32_t rows, uint32_t dim,
                                         uint32_t mode, uint32_t dst_stride) {
    // The device fast kernel assigns a lane group per block; the arithmetic is the same block quantiser.
    vj_ds41_cpu_fp4_row(src, dst, rows, dim, mode, dst_stride);
}

extern "C" void vj_ds41_cpu_idx_select_fast(const float* score, int32_t* sel, uint8_t* cand_mask,
                                            uint32_t n, uint32_t flags, uint32_t block_size, uint32_t topk_blocks) {
    uint32_t keys[kFastMiscKeyCap];
    if ((flags & 1u) && cand_mask && n > 0u) {
        const uint32_t bs = block_size ? block_size : 8u;
        const uint32_t kblocks = topk_blocks ? topk_blocks : 2048u;
        const uint32_t nb = (n + bs - 1u) / bs;
        const uint32_t last = (n - 1u) / bs;
        const uint32_t kb = kblocks < nb ? kblocks : nb;
        const bool cache_blocks = nb <= kFastMiscKeyCap;
        if (cache_blocks)
            for (uint32_t b = 0u; b < nb; ++b)
                keys[b] = block_key_from_scores(score, n, bs, b, last);
        uint32_t hist[256], prefix = 0u, remaining = kb;
        for (int pass = 3; pass >= 0; --pass) {
            for (int i = 0; i < 256; ++i) hist[i] = 0u;
            const uint32_t sh = (uint32_t)pass * 8u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t key = cache_blocks ? keys[b] : block_key_from_scores(score, n, bs, b, last);
                const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
                if (match) ++hist[(key >> sh) & 255u];
            }
            uint32_t total = 0u;
            for (int i = 0; i < 256; ++i) total += hist[i];
            const uint32_t target = total - remaining;
            uint32_t acc = 0u, d = 0u;
            for (uint32_t i = 0u; i < 256u; ++i) {
                acc += hist[i];
                if (acc > target) { d = i; break; }
            }
            prefix = (prefix << 8) | d;
            remaining = acc - target;
        }
        const uint32_t thr = prefix, rem = remaining;
        uint32_t tie_seen = 0u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t key = cache_blocks ? keys[b] : block_key_from_scores(score, n, bs, b, last);
            const bool tie = key == thr;
            bool keep = (key > thr) || (tie && (tie_seen < rem));
            if (key == kFastMiscNegInfKey) keep = false;
            const uint32_t lo = b * bs;
            for (uint32_t i = 0u; i < bs; ++i) {
                const uint32_t pt = lo + i;
                if (pt < n) cand_mask[pt] = keep ? 1u : 0u;
            }
            if (tie) ++tie_seen;
        }
    }
    if (n == 0u) {
        for (uint32_t j = 0u; j < 512u; ++j) sel[j] = -1;
        return;
    }
    const bool cache_keys = n <= kFastMiscKeyCap;
    if (cache_keys) {
        for (uint32_t t = 0u; t < n; ++t) keys[t] = vj_csa::float_key(score[t]);
        if ((flags & 2u) && cand_mask)
            for (uint32_t t = 0u; t < n; ++t)
                if (!cand_mask[t]) keys[t] = kFastMiscNegInfKey;
    }
    const uint32_t kth = n < 512u ? n : 512u;
    uint32_t hist[256], prefix = 0u, remaining = kth;
    for (int pass = 3; pass >= 0; --pass) {
        for (int i = 0; i < 256; ++i) hist[i] = 0u;
        const uint32_t sh = (uint32_t)pass * 8u;
        for (uint32_t t = 0u; t < n; ++t) {
            uint32_t key;
            if (cache_keys) key = keys[t];
            else {
                float f = score[t];
                if ((flags & 2u) && cand_mask && !cand_mask[t]) f = vj_csa::neg_inf_f();
                key = vj_csa::float_key(f);
            }
            const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
            if (match) ++hist[(key >> sh) & 255u];
        }
        uint32_t total = 0u;
        for (int i = 0; i < 256; ++i) total += hist[i];
        const uint32_t target = total - remaining;
        uint32_t acc = 0u, d = 0u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            acc += hist[i];
            if (acc > target) { d = i; break; }
        }
        prefix = (prefix << 8) | d;
        remaining = acc - target;
    }
    const uint32_t thr = prefix, rem = remaining;
    uint32_t tie_seen = 0u, list_cnt = 0u;
    for (uint32_t t = 0u; t < n; ++t) {
        uint32_t key;
        if (cache_keys) key = keys[t];
        else {
            float f = score[t];
            if ((flags & 2u) && cand_mask && !cand_mask[t]) f = vj_csa::neg_inf_f();
            key = vj_csa::float_key(f);
        }
        const bool tie = key == thr;
        const bool take = (key > thr) || (tie && (tie_seen < rem));
        if (take && list_cnt < 512u) sel[list_cnt++] = (int32_t)t;
        if (tie) ++tie_seen;
    }
    for (uint32_t j = list_cnt; j < 512u; ++j) sel[j] = -1;
}

static void csa_cpu_ref_head(const vjds41spec::MlaLatentArgs& a, uint32_t head, uint32_t cmp_visible,
                             float o[512]) {
    const float* qh = (const float*)(uintptr_t)a.qh;
    const float* sink = (const float*)(uintptr_t)a.sink;
    const uint32_t total_slots = 128u + a.n_sel;
    const uint32_t qslot = head - csa_head0(a);
    float ql[512];
    for (uint32_t d = 0u; d < 512u; ++d) ql[d] = qh[(size_t)qslot * 512u + d];
    float sc[640];
    for (uint32_t t = 0u; t < 640u; ++t) sc[t] = vj_csa::neg_inf_f();
    for (uint32_t t = 0u; t < total_slots; ++t) {
        csa_gcu8* row = nullptr;
        bool iswin = false;
        if (!csa_resolve_row(a, t, cmp_visible, &row, &iswin)) continue;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < 512u; ++d) {
            const float kv = iswin ? vj_csa::decode_window_elem(row, d, 512u)
                                   : vj_csa::decode_cmp_elem(row, d, 512u);
            dot += ql[d] * kv;
        }
        sc[t] = dot * a.softmax_scale;
    }
    float m = -1e30f;
    for (uint32_t t = 0u; t < 640u; ++t) {
        if (sc[t] > m) m = sc[t];
    }
    float den = 0.0f;
    for (uint32_t t = 0u; t < 640u; ++t) {
        const float s = sc[t];
        const float w = (s > vj_csa::neg_inf_f()) ? expf(s - m) : 0.0f;
        sc[t] = w;
        den += w;
    }
    den += expf(sink[head] - m);
    for (uint32_t d = 0u; d < 512u; ++d) o[d] = 0.0f;
    for (uint32_t t = 0u; t < total_slots; ++t) {
        const float w = sc[t];
        if (w == 0.0f) continue;
        csa_gcu8* row = nullptr;
        bool iswin = false;
        if (!csa_resolve_row(a, t, cmp_visible, &row, &iswin)) continue;
        for (uint32_t d = 0u; d < 512u; ++d) {
            const float kv = iswin ? vj_csa::decode_window_elem(row, d, 512u)
                                   : vj_csa::decode_cmp_elem(row, d, 512u);
            o[d] += w * kv;
        }
    }
    for (uint32_t d = 0u; d < 512u; ++d) o[d] /= den;
}

static void csa_cpu_store_head(const vjds41spec::MlaLatentArgs& a, uint32_t head, const float* rope, float o[512]) {
    for (uint32_t pair = 0u; pair < 32u; ++pair) {
        const float angle = (float)a.pos * rope[pair];
        float s, c;
        vj_csa::sincosf_local(angle, &s, &c);
        const uint32_t d = 512u - 64u + 2u * pair;
        float o0, o1;
        vj_csa::rope_pair(o[d], o[d + 1u], c, s, -1, &o0, &o1);
        o[d] = vj_csa::bf16_round(o0);
        o[d + 1u] = vj_csa::bf16_round(o1);
    }
    if (a.flags & 1u) {
        uint16_t* ob = (uint16_t*)(uintptr_t)a.oq;
        for (uint32_t d = 0u; d < 512u; ++d) ob[(size_t)head * 512u + d] = vj_csa::f32_to_bf16(o[d]);
    } else {
        uint8_t* oq = (uint8_t*)(uintptr_t)a.oq;
        uint8_t* os = (uint8_t*)(uintptr_t)a.os;
        for (uint32_t g = 0u; g < 16u; ++g) {
            float x[32];
            for (uint32_t i = 0u; i < 32u; ++i) x[i] = o[g * 32u + i];
            uint8_t codes[32];
            uint8_t sb;
            vj_csa::window_quant_block(x, codes, &sb);
            for (uint32_t i = 0u; i < 32u; ++i) oq[(size_t)head * 512u + g * 32u + i] = codes[i];
            os[(size_t)head * 16u + g] = sb;
        }
    }
}

extern "C" uint32_t vj_ds41_cpu_csa_attn(const vjds41spec::MlaLatentArgs& a) {
    uint32_t cmp_visible = 0u;
    if (!csa_validate_args(a, &cmp_visible)) {
        if (a.status) *((uint32_t*)(uintptr_t)a.status) = 1u;
        return 1u;
    }
    const float* rope = (const float*)(uintptr_t)a.rope;
    const uint32_t h0 = csa_head0(a), lh = csa_local_heads(a);
    if (a.flags & 1u) {
        uint16_t* ob = (uint16_t*)(uintptr_t)a.oq;
        for (uint32_t h = 0u; h < a.heads; ++h)
            if (h < h0 || h >= h0 + lh)
                for (uint32_t d = 0u; d < 512u; ++d) ob[(size_t)h * 512u + d] = 0u;
    }
    for (uint32_t l = 0u; l < lh; ++l) {
        const uint32_t head = h0 + l;
        float o[512];
        csa_cpu_ref_head(a, head, cmp_visible, o);
        for (uint32_t d = 0u; d < 512u; ++d) o[d] = vj_csa::bf16_round(o[d]);
        csa_cpu_store_head(a, head, rope, o);
    }
    return 0u;
}

// Offline mirror of the split-KV vj_ds41_csa_attn path: exact active window/compressed span,
// zero-barrier small-span fast path, fixed wave64 dot tree and pairwise wave merge,
// then the scalar kernel's deterministic split-order merge. Uses the host expf/sincos primitives.
// Writes the pre-quantisation fp32 attention output (before the BF16 output round / inverse RoPE) to pre_out
// when non-null, and the final output exactly as vj_ds41_cpu_csa_attn does.
extern "C" uint32_t vj_ds41_cpu_csa_attn_split(const vjds41spec::MlaLatentArgs& a, uint32_t wph, float* pre_out) {
    uint32_t cmp_visible = 0u;
    if (!csa_validate_args(a, &cmp_visible)) {
        if (a.status) *((uint32_t*)(uintptr_t)a.status) = 1u;
        return 1u;
    }
    if (wph == 0u || wph > 4u) {
        if (a.status) *((uint32_t*)(uintptr_t)a.status) = 1u;
        return 1u;
    }
    const float* qh = (const float*)(uintptr_t)a.qh;
    const float* sink = (const float*)(uintptr_t)a.sink;
    const float* rope = (const float*)(uintptr_t)a.rope;
    const uint32_t win_n = (a.pos < 127u) ? (a.pos + 1u) : 128u;
    const uint32_t cmp_n = (cmp_visible > 0u) ? (a.n_sel < cmp_visible ? a.n_sel : cmp_visible) : 0u;
    const uint32_t active_lo = 128u - win_n;
    const uint32_t active_hi = 128u + cmp_n;
    const uint32_t total_active = active_hi - active_lo;
    const bool fast = (wph > 1u && total_active <= 64u);
    const bool split_mode = (wph > 1u && !fast);
    const uint32_t nsp = split_mode ? wph : 1u;
    const auto exp_le0 = [](float x) { return x < -87.0f ? 0.0f : expf(x); };
    static thread_local float split_acc[4][512];
    static thread_local float wave_acc[4][512];
    const uint32_t h0 = csa_head0(a), lh = csa_local_heads(a);
    if (a.flags & 1u) {
        uint16_t* ob = (uint16_t*)(uintptr_t)a.oq;
        for (uint32_t h = 0u; h < a.heads; ++h)
            if (h < h0 || h >= h0 + lh)
                for (uint32_t d = 0u; d < 512u; ++d) ob[(size_t)h * 512u + d] = 0u;
    }
    for (uint32_t lhead = 0u; lhead < lh; ++lhead) {
        const uint32_t head = h0 + lhead;
        float ql[512];
        for (uint32_t d = 0u; d < 512u; ++d) ql[d] = qh[(size_t)lhead * 512u + d];
        float split_m[4], split_l[4];
        for (uint32_t sp = 0u; sp < nsp; ++sp) {
            uint32_t lo = active_lo;
            uint32_t hi = active_hi;
            if (split_mode) {
                lo = active_lo + static_cast<uint32_t>((static_cast<uint64_t>(total_active) * sp) / wph);
                hi = active_lo + static_cast<uint32_t>((static_cast<uint64_t>(total_active) * (sp + 1u)) / wph);
            }
            float wm[4], wl[4];
            for (uint32_t wave = 0u; wave < 4u; ++wave) {
                for (uint32_t d = 0u; d < 512u; ++d) wave_acc[wave][d] = 0.0f;
                float m = -1e30f;
                float l = 0.0f;
                for (uint32_t t = lo + ((wave - lo) & 3u); t < hi; t += 4u) {
                    csa_gcu8* row = nullptr;
                    bool iswin = false;
                    if (!csa_resolve_row(a, t, cmp_visible, &row, &iswin)) continue;
                    float kv[512];
                    float dot[64]{};
                    for (uint32_t d = 0u; d < 512u; ++d) {
                        const float v = iswin ? vj_csa::decode_window_elem(row, d, 512u)
                                              : vj_csa::decode_cmp_elem(row, d, 512u);
                        kv[d] = v;
                        dot[d / 8u] = fmaf(ql[d], v, dot[d / 8u]);
                    }
                    const uint32_t xor_order[] = {16, 8, 4, 2, 1, 32};
                    for (uint32_t mask : xor_order)
                        for (uint32_t lane = 0; lane < 64; ++lane)
                            if (!(lane & mask)) dot[lane] += dot[lane ^ mask];
                    const float s = dot[0] * a.softmax_scale;
                    if (s > m) {
                        const float alpha = exp_le0(m - s);
                        l = fmaf(l, alpha, 1.0f);
                        for (uint32_t d = 0u; d < 512u; ++d)
                            wave_acc[wave][d] = fmaf(wave_acc[wave][d], alpha, kv[d]);
                        m = s;
                    } else {
                        const float w = exp_le0(s - m);
                        l += w;
                        for (uint32_t d = 0u; d < 512u; ++d)
                            wave_acc[wave][d] = fmaf(w, kv[d], wave_acc[wave][d]);
                    }
                }
                wm[wave] = m;
                wl[wave] = l;
            }
            float ml = wm[0];
            for (uint32_t wave = 1u; wave < 4u; ++wave)
                if (wm[wave] > ml) ml = wm[wave];
            if (ml < -1e30f) ml = -1e30f;
            float ll = 0.0f;
            float wa[4];
            for (uint32_t wave = 0u; wave < 4u; ++wave) {
                wa[wave] = exp_le0(wm[wave] - ml);
                ll = fmaf(wl[wave], wa[wave], ll);
            }
            for (uint32_t d = 0u; d < 512u; ++d) {
                const float p01 = fmaf(wave_acc[1][d], wa[1], wave_acc[0][d] * wa[0]);
                const float p23 = fmaf(wave_acc[3][d], wa[3], wave_acc[2][d] * wa[2]);
                split_acc[sp][d] = p01 + p23;
            }
            split_m[sp] = ml;
            split_l[sp] = ll;
        }
        float m = split_m[0];
        for (uint32_t sp = 1u; sp < nsp; ++sp)
            if (split_m[sp] > m) m = split_m[sp];
        if (m < -1e30f) m = -1e30f;
        float sa[4];
        float den = split_l[0];
        if (split_mode) {
            den = 0.0f;
            for (uint32_t sp = 0u; sp < nsp; ++sp) {
                sa[sp] = exp_le0(split_m[sp] - m);
                den = fmaf(split_l[sp], sa[sp], den);
            }
        }
        den += exp_le0(sink[head] - m);
        float o[512];
        for (uint32_t d = 0u; d < 512u; ++d) {
            float sum = split_acc[0][d];
            if (split_mode) {
                sum = 0.0f;
                for (uint32_t sp = 0u; sp < nsp; ++sp) sum = fmaf(split_acc[sp][d], sa[sp], sum);
            }
            o[d] = sum / den;
        }
        if (pre_out)
            for (uint32_t d = 0u; d < 512u; ++d) pre_out[(size_t)head * 512u + d] = o[d];
        for (uint32_t d = 0u; d < 512u; ++d) o[d] = vj_csa::bf16_round(o[d]);
        csa_cpu_store_head(a, head, rope, o);
    }
    return 0u;
}

// Pre-quantisation fp32 attention output of the reference single-workgroup CSA path.
extern "C" uint32_t vj_ds41_cpu_csa_attn_pre_f32(const vjds41spec::MlaLatentArgs& a, float* pre_out) {
    uint32_t cmp_visible = 0u;
    if (!csa_validate_args(a, &cmp_visible)) {
        if (a.status) *((uint32_t*)(uintptr_t)a.status) = 1u;
        return 1u;
    }
    const uint32_t h0 = csa_head0(a), lh = csa_local_heads(a);
    for (uint32_t l = 0u; l < lh; ++l) {
        const uint32_t head = h0 + l;
        float o[512];
        csa_cpu_ref_head(a, head, cmp_visible, o);
        if (pre_out)
            for (uint32_t d = 0u; d < 512u; ++d) pre_out[(size_t)head * 512u + d] = o[d];
    }
    return 0u;
}
#endif  // VJ_DS41_CSA_CPU_EMU
