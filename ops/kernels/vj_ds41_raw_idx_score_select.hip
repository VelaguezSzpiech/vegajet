// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in VJ_DS41_RAW_IDX_FUSE=1 fused raw M=1 indexer score + select kernel.
//
// Replaces the two launches vj_ds41_idx_score + vj_ds41_idx_select_fast with ONE
// 256-thread workgroup:
//   * cv <= 512: the four wave64s score up to four rows in parallel with the exact
//     vj_ds41_idx_score 8-lane-per-head reduction and 32-slot head sum order; scores
//     stay in 2 KB of LDS. Since the kernel top-k is min(n, 512), the selected list
//     is the direct 0..n-1 identity (still building the level-1 candidate mask when
//     flags bit 0 is requested). No global score traffic occurs on this path.
//   * cv > 512: scores are written to the score scratch and the exact four-pass
//     radix selector (64-lane suffix threshold scan, cached-free global keys) runs
//     inside the same launch.
// Optionally (flags bit 2) the raw iq fp32 image is E8M0-32 FP4-quantised into the
// iq scratch first (bit-exact vj_ds41_fp4_row_fast mode 0). When cv <= 512 and only
// the level-2 mask is consumed (flags bit 1, no bit 0), neither fp4 nor scoring is
// observable and both are skipped inside the kernel.
//
// GPU-safety notes (w55g audit):
//   * The four wave64s double-buffer s_hs[par][wave][32] and synchronize once per 4-row
//     batch; the alternating parity plus the per-batch __syncthreads() guarantees the
//     lane-0 head sum of batch B completes before batch B+2 reuses that buffer.
//   * Fused fp4 of iq writes global scratch, then __threadfence() (gfx906 emits
//     buffer_wbinvl1_vol) + __syncthreads() before any score load of that image.
//   * The coalesced 8-lane block-key reduction uses xor 4/2/1 inside aligned 8-lane
//     groups (all lanes of a group are uniformly active), matching block_key_from_scores.
//   * cv <= 512 top-k is min(n,512) = n, so the selected list is the ascending identity
//     even when flags bit1 masks scores; the mask (flags bit0) is still built exactly
//     with the same four-pass radix / index-order tie break as idx_select_fast.
//
// Offline CPU replay: compile with -DVJ_DS41_RAW_IDX_CPU_EMU and call
// vj_ds41_raw_idx_score_select_cpu(args).
#include "ops/kernels/vj_ds41_raw_idx_score_select.hpp"
#include "ops/kernels/vj_ds41_csa_common.hpp"

namespace vjrawidx {
namespace rawidx_impl {

#if defined(VJ_DS41_RAW_IDX_CPU_EMU)

static inline float raw_idx_absf(float x) { return vj_csa::absf(x); }

static void cpu_fp4_iq(const Args& a) {
    const float* src = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.iq_raw));
    float* dst = reinterpret_cast<float*>(static_cast<uintptr_t>(a.iq));
    const uint32_t nb = a.dim >> 5;
    const float floor_v = 6.0f * vj_csa::pow2i(-126);
    for (uint32_t r = 0; r < a.heads; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            const float* srow = src + size_t(r) * a.dim + b * 32u;
            float* drow = dst + size_t(r) * a.dim + b * 32u;
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) {
                const float v = raw_idx_absf(srow[j]);
                if (v > amax) amax = v;
            }
            if (amax < floor_v) amax = floor_v;
            float s = 0.0f;
            vj_csa::e8m0_ceil_byte(amax * (1.0f / 6.0f), &s);
            for (uint32_t j = 0; j < 32u; ++j) {
                float t = srow[j] / s;
                if (t > 6.0f) t = 6.0f;
                if (t < -6.0f) t = -6.0f;
                drow[j] = vj_csa::e2m1_dec(vj_csa::e2m1_enc(t)) * s;
            }
        }
    }
}

static void cpu_score(const Args& a, float* out) {
    const float* iq = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.iq));
    const float* ikey = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.ikey));
    const float* iw = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.iw));
    const float factor = 1.0f / sqrtf((float)a.dim * (float)a.heads);
    const bool mx4 = (a.flags & kSelIkeyMx4) != 0u;  // VJ_DS41_IKEY_MXFP4 packed rows
    const uint8_t* kb = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(a.ikey));
    const uint32_t rb = vj_csa::ikey_mx4_row_bytes(a.dim);
    for (uint32_t t = 0; t < a.n; ++t) {
        float s = 0.0f;
        for (uint32_t h = 0; h < a.heads; ++h) {
            float dot = 0.0f;
            const float* q = iq + size_t(h) * a.dim;
            if (mx4) {
                const uint8_t* k = kb + size_t(t) * rb;
                for (uint32_t d = 0; d < a.dim; ++d) dot += q[d] * vj_csa::decode_ikey_mx4_elem(k, d, a.dim);
            } else {
                const float* k = ikey + size_t(t) * a.dim;
                for (uint32_t d = 0; d < a.dim; ++d) dot += q[d] * k[d];
            }
            s += (dot > 0.0f ? dot : 0.0f) * iw[h];
        }
        out[t] = s * factor;
    }
}

static uint32_t cpu_block_key(const float* score, uint32_t n, uint32_t bs, uint32_t b, uint32_t last) {
    if (b == last) return 0xff800000u;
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

static void cpu_build_mask(const float* score, uint8_t* cand_mask, uint32_t n, uint32_t bs, uint32_t kblocks) {
    const uint32_t nb = (n + bs - 1u) / bs;
    const uint32_t last = (n - 1u) / bs;
    const uint32_t kb = kblocks < nb ? kblocks : nb;
    uint32_t hist[256];
    uint32_t prefix = 0u, remaining = kb;
    for (int pass = 3; pass >= 0; --pass) {
        for (int i = 0; i < 256; ++i) hist[i] = 0u;
        const uint32_t sh = (uint32_t)pass * 8u;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t key = cpu_block_key(score, n, bs, b, last);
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
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t key = cpu_block_key(score, n, bs, b, last);
        const bool tie = key == thr;
        bool keep = (key > thr) || (tie && (tie_seen < rem));
        if (key == 0x007fffffu) keep = false;
        const uint32_t lo = b * bs;
        for (uint32_t i = 0; i < bs; ++i) {
            const uint32_t pt = lo + i;
            if (pt < n) cand_mask[pt] = keep ? 1u : 0u;
        }
        if (tie) ++tie_seen;
    }
}

static void cpu_select(const float* score, int32_t* sel, uint8_t* cand_mask, const Args& a) {
    if ((a.flags & 1u) && cand_mask && a.n > 0u) {
        const uint32_t bs = a.block_size ? a.block_size : 8u;
        const uint32_t kb = a.topk_blocks ? a.topk_blocks : 2048u;
        cpu_build_mask(score, cand_mask, a.n, bs, kb);
    }
    if (a.n == 0u) {
        for (uint32_t j = 0; j < 512u; ++j) sel[j] = -1;
        return;
    }
    const uint32_t kth = a.n < 512u ? a.n : 512u;
    uint32_t hist[256], prefix = 0u, remaining = kth;
    for (int pass = 3; pass >= 0; --pass) {
        for (int i = 0; i < 256; ++i) hist[i] = 0u;
        const uint32_t sh = (uint32_t)pass * 8u;
        for (uint32_t t = 0; t < a.n; ++t) {
            float f = score[t];
            if ((a.flags & 2u) && cand_mask && !cand_mask[t]) f = vj_csa::neg_inf_f();
            const uint32_t key = vj_csa::float_key(f);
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
    for (uint32_t t = 0; t < a.n; ++t) {
        float f = score[t];
        if ((a.flags & 2u) && cand_mask && !cand_mask[t]) f = vj_csa::neg_inf_f();
        const uint32_t key = vj_csa::float_key(f);
        const bool tie = (key == thr);
        const bool take = (key > thr) || (tie && (tie_seen < rem));
        if (take && list_cnt < 512u) sel[list_cnt++] = (int32_t)t;
        if (tie) ++tie_seen;
    }
    for (uint32_t j = list_cnt; j < 512u; ++j) sel[j] = -1;
}

#else  // device build

using GF32 = float __attribute__((address_space(1)))*;
using GCF32 = const float __attribute__((address_space(1)))*;
using GI32 = int32_t __attribute__((address_space(1)))*;
using GU8 = uint8_t __attribute__((address_space(1)))*;
using GU64 = uint64_t __attribute__((address_space(1)))*;
using GCU32 = const uint32_t __attribute__((address_space(1)))*;

template <class P>
__device__ __forceinline__ P raw_gptr(uint64_t va) {
    return reinterpret_cast<P>(va);
}

__device__ __forceinline__ void raw_drain() {
    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
}

// vj_ds41_idx_select_fast candidate mask build over a generic score array
// (shared LDS image or the global fallback scratch). The shared hist/shv arrays
// are passed in from the kernel's single workgroup.
template <class SP>
__device__ __forceinline__ void build_mask(SP score, GU8 cand_mask, uint32_t n, uint32_t bs, uint32_t kblocks,
                                           uint32_t tid, uint32_t wave, uint32_t lane,
                                           uint32_t* hist, uint32_t* shv, uint32_t* bkeys) {
    const uint32_t nb = (n + bs - 1u) / bs;
    const uint32_t last = (n - 1u) / bs;
    const uint32_t kb = kblocks < nb ? kblocks : nb;
    // Coalesced block keys: 8 lanes per block (contiguous LDS/global reads, no
    // stride-8 bank conflicts). Both n<=512 (32 groups) and n<=4096 (<=512
    // blocks) fit the 512-entry key scratch. Other block sizes keep the direct
    // block_key path so the exact contract is preserved.
    const bool cache_keys = (bs == 8u && nb <= 512u);
    if (cache_keys) {
        const uint32_t sub8 = tid & 7u;
        const uint32_t g = tid >> 3;  // 32 groups per 256-thread WG
        for (uint32_t b = g; b < nb; b += 32u) {
            uint32_t key = 0xff800000u;
            if (b != last) {
                const float v = score[b * 8u + sub8];
                float mx = vj_csa::neg_inf_f();
                if (v > mx) mx = v;
#pragma unroll
                for (uint32_t off = 4u; off >= 1u; off >>= 1) {
                    const float o = __shfl_xor(mx, static_cast<int>(off), 64);
                    if (o > mx) mx = o;
                }
                key = vj_csa::float_key(mx);
            }
            if (sub8 == 0u) bkeys[b] = key;
        }
        __syncthreads();
    }
    uint32_t prefix = 0u, remaining = kb;
    for (int pass = 3; pass >= 0; --pass) {
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t sh = (uint32_t)pass * 8u;
        for (uint32_t b = tid; b < nb; b += 256u) {
            uint32_t key;
            if (cache_keys) key = bkeys[b];
            else if (b == last) key = 0xff800000u;
            else {
                float mx = vj_csa::neg_inf_f();
                const uint32_t lo = b * bs;
                uint32_t hi = lo + bs;
                if (hi > n) hi = n;
                for (uint32_t t = lo; t < hi; ++t) {
                    const float v = score[t];
                    if (v > mx) mx = v;
                }
                key = vj_csa::float_key(mx);
            }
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
        if (valid) {
            if (cache_keys) key = bkeys[b];
            else if (b == last) key = 0xff800000u;
            else {
                float mx = vj_csa::neg_inf_f();
                const uint32_t lo = b * bs;
                uint32_t hi = lo + bs;
                if (hi > n) hi = n;
                for (uint32_t t = lo; t < hi; ++t) {
                    const float v = score[t];
                    if (v > mx) mx = v;
                }
                key = vj_csa::float_key(mx);
            }
        }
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
            if (key == 0x007fffffu) keep = false;
            const uint32_t lo = b * bs;
            if (bs == 8u && lo + 8u <= n) {
                *reinterpret_cast<GU64>(cand_mask + lo) = keep ? 0x0101010101010101ull : 0ull;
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

__device__ __forceinline__ void select_global(GCF32 score, GI32 sel, GU8 cand_mask, uint32_t n,
                                              uint32_t flags, uint32_t bs, uint32_t kblocks,
                                              uint32_t tid, uint32_t wave, uint32_t lane,
                                              uint32_t* hist, uint32_t* shv, int32_t* slist) {
    if ((flags & 1u) && cand_mask && n > 0u)
        build_mask<GCF32>(score, cand_mask, n, bs ? bs : 8u, kblocks ? kblocks : 2048u, tid, wave, lane, hist, shv,
                          reinterpret_cast<uint32_t*>(slist));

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
        const uint64_t bs_ballot = __ballot(take);
        const uint32_t before_s = (uint32_t)__popcll(bs_ballot & ((1ull << lane) - 1ull));
        if (lane == 0u) hist[wave] = (uint32_t)__popcll(bs_ballot);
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

#endif  // CPU_EMU

}  // namespace rawidx_impl
}  // namespace vjrawidx

#if !defined(VJ_DS41_RAW_IDX_CPU_EMU)
// -DVJ_RAW_IDX_IKEY_MX4 builds the VJ_DS41_IKEY_MXFP4=1 twin (vj_ds41_raw_idx_score_select_mx4.hsaco): packed
// MXFP4 ikey rows (dim 128, 68 B), decoded to the identical fp32 key values; every head accumulates in the
// identical per-lane order, so scores / mask / selection are bit-identical to this kernel on the fp32 rows.
// The default object is byte-identical (all twin code is behind the macro).
#if defined(VJ_RAW_IDX_IKEY_MX4)
#define VJ_RAW_IDX_KERNEL vj_ds41_raw_idx_score_select_mx4
#else
#define VJ_RAW_IDX_KERNEL vj_ds41_raw_idx_score_select
#endif
extern "C" __global__ __launch_bounds__(256, 6)
void VJ_RAW_IDX_KERNEL(vjrawidx::Args a) {
    using namespace vjrawidx;
    using namespace vjrawidx::rawidx_impl;
#if !defined(VJ_RAW_IDX_IKEY_MX4)
    __shared__ float s_score[vjrawidx::kLdsScoreCap];
#endif
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_shv[8];
    __shared__ int32_t s_slist[vjrawidx::kSelCap];
    __shared__ float s_hs[2][4][32];  // double-buffered 32-slot head sums (no barrier per row)

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;
    const bool valid_args = a.heads > 0u && a.heads <= vjrawidx::kMaxHeads && a.dim > 0u &&
#if defined(VJ_RAW_IDX_IKEY_MX4)
                            (a.flags & vjrawidx::kSelIkeyMx4) != 0u && a.dim == vjrawidx::kIkeyMx4Dim;
#else
                            (!(a.flags & vjrawidx::kSelFuseFp4) || (a.dim & 31u) == 0u);
#endif
    if (valid_args) {
    const bool need_scores = a.n > vjrawidx::kLdsScoreCap || (a.flags & vjrawidx::kSelBuildMask) != 0u;
    if ((a.flags & vjrawidx::kSelFuseFp4) && need_scores) {
        const GCF32 src = raw_gptr<GCF32>(a.iq_raw);
        GF32 dst = raw_gptr<GF32>(a.iq);
        const uint32_t nb = a.dim >> 5;
        const uint32_t total = a.heads * nb;
        const uint32_t lane32 = tid & 31u;
        const float floor_v = 6.0f * vj_csa::pow2i(-126);
        for (uint32_t group = tid >> 5; group < total; group += 8u) {
            const uint32_t r = group / nb, b = group - r * nb;
            const GCF32 srow = src + size_t(r) * a.dim + b * 32u;
            GF32 drow = dst + size_t(r) * a.dim + b * 32u;
            const float x = srow[lane32];
            float amax = vj_csa::absf(x);
#pragma unroll
            for (uint32_t off = 16u; off >= 1u; off >>= 1) {
                const float o = __shfl_xor(amax, static_cast<int>(off), 32);
                if (o > amax) amax = o;
            }
            if (amax < floor_v) amax = floor_v;
            float s = 0.0f;
            vj_csa::e8m0_ceil_byte(amax * (1.0f / 6.0f), &s);
            float t = x / s;
            if (t > 6.0f) t = 6.0f;
            if (t < -6.0f) t = -6.0f;
            drow[lane32] = vj_csa::e2m1_dec(vj_csa::e2m1_enc(t)) * s;
        }
        __threadfence();
        __syncthreads();
    }

#if defined(VJ_RAW_IDX_IKEY_MX4)
    {
        // One scoring loop for both regimes, always into the rank-local global score scratch (n <= 512: only when
        // the level-1 mask is built; n > 512: for the radix selector) so a single build_mask instantiation serves
        // both (.text <= 16 KiB). Decode each packed key element once per lane, accumulate four heads.
        const bool lds_scores = a.n <= vjrawidx::kLdsScoreCap;
        const bool build = (a.flags & vjrawidx::kSelBuildMask) && a.cand_mask && a.n > 0u;
        if (!lds_scores || build) {
            const GCF32 qbase = raw_gptr<GCF32>(a.iq);
            const GCU32 kwords = raw_gptr<GCU32>(a.ikey);  // 17 dwords per 128-wide row
            const GCF32 iw = raw_gptr<GCF32>(a.iw);
            GF32 score = raw_gptr<GF32>(a.score);
            const uint32_t hl = lane >> 3;
            const uint32_t lane8 = lane & 7u;
            uint32_t batch = 0u;
            for (uint32_t t0 = 0u; t0 < a.n; t0 += 4u, ++batch) {
                const uint32_t t = t0 + wave;
                const bool active = t < a.n;
                const uint32_t par = batch & 1u;
                float d4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (active)
                    vj_csa::ikey_mx4_dot4_lane8<vjrawidx::kIkeyMx4Dim>(qbase + size_t(hl) * vjrawidx::kIkeyMx4Dim,
                                                                     kwords + size_t(t) * 17u, lane8, hl, a.heads, d4);
#pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint32_t h = 8u * g + hl;
                    float my = 0.0f;
                    float dot = d4[g];
                    dot += __shfl_xor(dot, 1, 64);
                    dot += __shfl_xor(dot, 2, 64);
                    dot += __shfl_xor(dot, 4, 64);
                    if (active && h < a.heads && lane8 == 0u)
                        my += (dot > 0.0f ? dot : 0.0f) * iw[h];
                    if (lane8 == 0u) s_hs[par][wave][h] = my;
                }
                __syncthreads();
                if (active && lane == 0u) {
                    float s = 0.0f;
#pragma unroll
                    for (int h = 0; h < 32; ++h) s += s_hs[par][wave][h];
                    const float factor = 1.0f / sqrtf((float)a.dim * (float)a.heads);
                    score[t] = s * factor;
                }
            }
            __threadfence();
            __syncthreads();
        }
        // Level-1 mask first (one call site for both regimes; select_global's own build is compiled out by
        // clearing flags bit 0, the same order select_global uses: mask build, then the masked top-k).
        if (build)
            build_mask<GCF32>(raw_gptr<GCF32>(a.score), raw_gptr<GU8>(a.cand_mask), a.n,
                              a.block_size ? a.block_size : 8u,
                              a.topk_blocks ? a.topk_blocks : 2048u,
                              tid, wave, lane, s_hist, s_shv,
                              reinterpret_cast<uint32_t*>(s_slist));
        if (lds_scores) {
            // kth = min(n, 512) = n for every cv <= 512: selection is the ascending identity.
            GI32 sel = raw_gptr<GI32>(a.sel);
            for (uint32_t j = tid; j < 512u; j += 256u) sel[j] = (j < a.n) ? (int32_t)j : -1;
        } else {
            __syncthreads();  // mask bytes (written by other threads) before the masked select reads them
            select_global(raw_gptr<GCF32>(a.score), raw_gptr<GI32>(a.sel),
                          raw_gptr<GU8>(a.cand_mask), a.n, a.flags & ~vjrawidx::kSelBuildMask,
                          a.block_size ? a.block_size : 8u, a.topk_blocks ? a.topk_blocks : 2048u,
                          tid, wave, lane, s_hist, s_shv, s_slist);
        }
    }
#else
    if (a.n <= vjrawidx::kLdsScoreCap) {
        if ((a.flags & vjrawidx::kSelBuildMask) && a.cand_mask && a.n > 0u) {
            const GCF32 qbase = raw_gptr<GCF32>(a.iq);
            const GCF32 kbase = raw_gptr<GCF32>(a.ikey);
            const GCF32 iw = raw_gptr<GCF32>(a.iw);
            const uint32_t hl = lane >> 3;
            const uint32_t lane8 = lane & 7u;
            uint32_t batch = 0u;
            for (uint32_t t0 = 0u; t0 < a.n; t0 += 4u, ++batch) {
                const uint32_t t = t0 + wave;
                const bool active = t < a.n;
                const uint32_t par = batch & 1u;
                #pragma unroll 1
                for (uint32_t hb = 0u; hb < 32u; hb += 8u) {
                    const uint32_t h = hb + hl;
                    float my = 0.0f;
                    float dot = 0.0f;
                    if (active && h < a.heads) {
                        const GCF32 q = qbase + size_t(h) * a.dim;
                        const GCF32 k = kbase + size_t(t) * a.dim;
                        for (uint32_t d = lane8; d < a.dim; d += 8u) dot += q[d] * k[d];
                    }
                    dot += __shfl_xor(dot, 1, 64);
                    dot += __shfl_xor(dot, 2, 64);
                    dot += __shfl_xor(dot, 4, 64);
                    if (active && h < a.heads && lane8 == 0u)
                        my += (dot > 0.0f ? dot : 0.0f) * iw[h];
                    if (lane8 == 0u) s_hs[par][wave][h] = my;
                }
                __syncthreads();
                if (active && lane == 0u) {
                    float s = 0.0f;
#pragma unroll
                    for (int h = 0; h < 32; ++h) s += s_hs[par][wave][h];
                    const float factor = 1.0f / sqrtf((float)a.dim * (float)a.heads);
                    s_score[t] = s * factor;
                }
            }
            __syncthreads();
            build_mask<const float*>(s_score, raw_gptr<GU8>(a.cand_mask), a.n,
                                     a.block_size ? a.block_size : 8u,
                                     a.topk_blocks ? a.topk_blocks : 2048u,
                                     tid, wave, lane, s_hist, s_shv,
                                     reinterpret_cast<uint32_t*>(s_slist));
        }
        // kth = min(n, 512) = n for every cv <= 512: selection is the ascending identity.
        GI32 sel = raw_gptr<GI32>(a.sel);
        for (uint32_t j = tid; j < 512u; j += 256u) sel[j] = (j < a.n) ? (int32_t)j : -1;
    } else {
    // ---- cv > 512: global score scratch + exact four-pass radix selector in the same WG.
    {
        const GCF32 qbase = raw_gptr<GCF32>(a.iq);
        const GCF32 kbase = raw_gptr<GCF32>(a.ikey);
        const GCF32 iw = raw_gptr<GCF32>(a.iw);
        GF32 score = raw_gptr<GF32>(a.score);
        const uint32_t hl = lane >> 3;
        const uint32_t lane8 = lane & 7u;
        uint32_t batch = 0u;
        for (uint32_t t0 = 0u; t0 < a.n; t0 += 4u, ++batch) {
            const uint32_t t = t0 + wave;
            const bool active = t < a.n;
            const uint32_t par = batch & 1u;
            #pragma unroll 1
            for (uint32_t hb = 0u; hb < 32u; hb += 8u) {
                const uint32_t h = hb + hl;
                float my = 0.0f;
                float dot = 0.0f;
                if (active && h < a.heads) {
                    const GCF32 q = qbase + size_t(h) * a.dim;
                    const GCF32 k = kbase + size_t(t) * a.dim;
                    for (uint32_t d = lane8; d < a.dim; d += 8u) dot += q[d] * k[d];
                }
                dot += __shfl_xor(dot, 1, 64);
                dot += __shfl_xor(dot, 2, 64);
                dot += __shfl_xor(dot, 4, 64);
                if (active && h < a.heads && lane8 == 0u)
                    my += (dot > 0.0f ? dot : 0.0f) * iw[h];
                if (lane8 == 0u) s_hs[par][wave][h] = my;
            }
            __syncthreads();
            if (active && lane == 0u) {
                float s = 0.0f;
#pragma unroll
                for (int h = 0; h < 32; ++h) s += s_hs[par][wave][h];
                const float factor = 1.0f / sqrtf((float)a.dim * (float)a.heads);
                score[t] = s * factor;
            }
        }
        __threadfence();
        __syncthreads();
    }
    select_global(raw_gptr<GCF32>(a.score), raw_gptr<GI32>(a.sel),
                  raw_gptr<GU8>(a.cand_mask), a.n, a.flags,
                  a.block_size ? a.block_size : 8u, a.topk_blocks ? a.topk_blocks : 2048u,
                  tid, wave, lane, s_hist, s_shv, s_slist);
    }
#endif
    }
    raw_drain();
}
#else
extern "C" void vj_ds41_raw_idx_score_select_cpu(const vjrawidx::Args& a) {
    using namespace vjrawidx;
    using namespace vjrawidx::rawidx_impl;
    if (a.heads == 0u || a.heads > 32u || a.dim == 0u) return;
    if ((a.flags & kSelFuseFp4) && (a.dim & 31u)) return;
    if ((a.flags & kSelIkeyMx4) && a.dim != kIkeyMx4Dim) return;
    const bool need_scores = a.n > 512u || (a.flags & kSelBuildMask) != 0u;
    if ((a.flags & kSelFuseFp4) && need_scores) cpu_fp4_iq(a);
    int32_t* sel = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(a.sel));
    uint8_t* cand_mask = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(a.cand_mask));
    if (a.n <= 512u) {
        if ((a.flags & kSelBuildMask) && cand_mask && a.n > 0u) {
            float local[512];
            // The _mx4 twin scores into the global scratch (its only score image); the fp32 kernel keeps LDS.
            float* score = (a.flags & kSelIkeyMx4) ? reinterpret_cast<float*>(static_cast<uintptr_t>(a.score)) : local;
            cpu_score(a, score);
            cpu_build_mask(score, cand_mask, a.n, a.block_size ? a.block_size : 8u,
                           a.topk_blocks ? a.topk_blocks : 2048u);
        }
        for (uint32_t j = 0u; j < 512u; ++j) sel[j] = (j < a.n) ? (int32_t)j : -1;
        return;
    }
    float* score = reinterpret_cast<float*>(static_cast<uintptr_t>(a.score));
    cpu_score(a, score);
    cpu_select(score, sel, cand_mask, a);
}
#endif
