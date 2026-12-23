// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_MLA_DECODE_FUSED=1: fused flash-latent MLA decode for DS41 M-token verify.
// (See the header comment in ops/kernels/vj_ds41_verify_mla_fused.hip and REPORT.md.)
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ops/kernels/vj_ds41_csa_common.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_verify_attn_abi.hpp"
#ifndef VJ_DS41_CSA_CPU_EMU
#define VJ_VERIFY_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "ops/kernels/vj_ds41_verify_macro.hpp"
#else
namespace vjverify {
inline uint32_t perm_nibble(uint32_t e) {
    const uint32_t j = 2u * (e >> 3) + (e & 1u);
    const uint32_t k = (e >> 1) & 3u;
    return 4u * j + k;
}
inline int32_t q8_round(float v, float inv) {
    int32_t q = static_cast<int32_t>(nearbyintf(v * inv));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}
inline float q8_scale(float mx) { return mx * (1.0f / 127.0f); }
inline float q8_inv(float mx) { return (mx > 0.0f) ? (127.0f / mx) : 0.0f; }
}
namespace vjmacro {
struct WoA { uint64_t scratch; uint32_t first_head, heads_per_group, groups, reserved; };
struct alignas(16) Long {
    vjds41verifyattn::CsaSplitKvMArgs base;
    WoA woa;
};
inline constexpr unsigned woa_offset(WoA w, unsigned head, unsigned M, unsigned token, unsigned b) {
    const unsigned h = head - w.first_head;
    return ((h / w.heads_per_group * M + token) * w.heads_per_group + h % w.heads_per_group) * 16 + b;
}
}
#endif

#if defined(VJ_DS41_CSA_CPU_EMU)
#include <math.h>
#define VJ_MLAF_HD inline
using VJ_MLAF_GU32 = uint32_t;
using VJ_MLAF_GCI32 = const int32_t;
#else
#define VJ_MLAF_HD __device__ __forceinline__
typedef __attribute__((address_space(1))) uint32_t VJ_MLAF_GU32;
typedef __attribute__((address_space(1))) const int32_t VJ_MLAF_GCI32;
#endif

namespace vjmlaf {

using namespace vjds41spec;
using namespace vjds41verifyattn;

struct alignas(8) float2v { float x, y; };
#ifndef VJ_DS41_CSA_CPU_EMU
struct alignas(16) float4v { float x, y, z, w; };
#else
struct alignas(16) float4v { float x, y, z, w; };
#endif

VJ_MLAF_HD uint32_t head0_of(const MlaLatentArgs& a) {
    return (a.flags & kMlaHead0Mask) >> kMlaHead0Shift;
}
VJ_MLAF_HD uint32_t local_heads_of(const MlaLatentArgs& a) {
    const uint32_t lh = (a.flags & kMlaHeadsMask) >> kMlaHeadsShift;
    return lh ? lh : a.heads;
}
VJ_MLAF_HD bool validate(const MlaLatentArgs& a, uint32_t* cv_out) {
    if (!a.status || !a.qh || !a.win || !a.cmp || !a.sel || !a.sink || !a.rope || !a.oq) return false;
    if (!(a.flags & 1u) && !a.os) return false;
    if (a.heads == 0u || a.heads > 64u || a.lat != 512u || a.rope_dim != 64u || a.window != 128u) return false;
    const uint32_t h0 = head0_of(a), lh = local_heads_of(a);
    if (!lh || h0 + lh > a.heads) return false;
    if (a.win_slots < 128u || a.win_stride < 528u || a.cmp_stride < 288u) return false;
    if (a.n_sel > 512u) return false;
    if (!(a.softmax_scale > 0.0f) || !(a.softmax_scale < 1.0f)) return false;
    if (a.pad > 16u) return false;
    if (cv_out) *cv_out = (a.pad > 0u) ? ((a.pos + 1u) / a.pad) : a.cmp_visible;
    return true;
}

// Same E4M3 -> fp32 * 2^-8 as vj_ds41_csa.hip::csa_e4m3_scaled8.
VJ_MLAF_HD float e4m3_scaled8(uint32_t c) {
#ifdef VJ_DS41_CSA_CPU_EMU
    return vj_csa::e4m3_dec(static_cast<uint8_t>(c)) * (1.0f / 256.0f);
#else
    const float v = __half2float(__ushort_as_half(static_cast<uint16_t>(
        ((c & 0x80u) << 8) | ((c & 0x7fu) << 7))));
    return ((c & 0x7fu) == 0x7fu) ? vj_csa::nan_f() : v;
#endif
}
VJ_MLAF_HD float exp_le0(float x) {
#ifdef VJ_DS41_CSA_CPU_EMU
    return (x < -87.0f) ? 0.0f : expf(x);
#else
    return (x < -87.0f) ? 0.0f : __expf(x);
#endif
}
#ifdef VJ_DS41_CSA_CPU_EMU
VJ_MLAF_HD float sum64(float v) {
    for (uint32_t mask : {16u, 8u, 4u, 2u, 1u, 32u}) {
        v += __shfl_xor(v, int(mask), 64);
    }
    return v;
}
#else
VJ_MLAF_HD float sum64(float v) {
    // Exact csa_ultra_sum64 order: xor16, xor8, xor4, dpp xor2, dpp xor1, xor32.
    v += vj_csa::u2f(__builtin_amdgcn_ds_swizzle(vj_csa::f2u(v), 0x401F));
    v += vj_csa::u2f(__builtin_amdgcn_ds_swizzle(vj_csa::f2u(v), 0x201F));
    v += vj_csa::u2f(__builtin_amdgcn_ds_swizzle(vj_csa::f2u(v), 0x101F));
    v += vj_csa::u2f(__builtin_amdgcn_mov_dpp(vj_csa::f2u(v), 0x4e, 15, 15, false));
    v += vj_csa::u2f(__builtin_amdgcn_mov_dpp(vj_csa::f2u(v), 0xb1, 15, 15, false));
    return v + __shfl_xor(v, 32, 64);
}
#endif

VJ_MLAF_HD uint32_t uniform_u32(uint32_t x) {
#ifdef VJ_DS41_CSA_CPU_EMU
    return x;
#else
    return __builtin_amdgcn_readfirstlane(x);
#endif
}

VJ_MLAF_HD uint64_t window_va(uint64_t win, uint64_t undo, uint32_t pos, uint32_t m,
                              uint32_t M, uint32_t t) {
    const uint32_t slot = (pos + 1u + t) & (vjds41verifyattn::kSlots - 1u);
    const uint32_t owner = (t + 1u + m) & (vjds41verifyattn::kSlots - 1u);
    return (owner > m && owner < M) ? undo + owner * kWinBytes : win + slot * kWinBytes;
}

#ifdef VJ_DS41_CSA_CPU_EMU
template <class T> VJ_MLAF_HD T* gptr(uint64_t va) { return reinterpret_cast<T*>(uintptr_t(va)); }
#else
template <class T> VJ_MLAF_HD T __attribute__((address_space(1)))* gptr(uint64_t va) {
    typedef T __attribute__((address_space(1))) GT;
    return reinterpret_cast<GT*>(uintptr_t(va));
}
#endif

struct alignas(16) MlafQ8Block { uint8_t q[32]; float scale; int32_t sum; };
static_assert(sizeof(MlafQ8Block) == 48 && offsetof(MlafQ8Block, scale) == 32);

VJ_MLAF_HD void emit_woa(const vjmacro::WoA w, unsigned head, unsigned m, unsigned pair, unsigned tid) {
    using namespace vjverify;
    if (head - w.first_head >= w.groups * w.heads_per_group) return;
    const float lo = __builtin_bit_cast(float, pair << 16);
    const float hi = __builtin_bit_cast(float, pair & 0xffff0000u);
#ifdef VJ_DS41_CSA_CPU_EMU
    // CPU emu: sequential per-thread lambda over the exact 16-lane group has the
    // same max and integer sum as the device DPP/swizzle tree.
    __shared__ float s_lo[256], s_hi[256];
    s_lo[tid] = lo; s_hi[tid] = hi;
    __syncthreads();
    const unsigned grp = tid >> 4u, l = tid & 15u;
    float mx = 0.0f;
    for (unsigned j = 0; j < 16u; ++j)
        mx = fmaxf(mx, fmaxf(fabsf(s_lo[grp * 16u + j]), fabsf(s_hi[grp * 16u + j])));
    const int x = q8_round(lo, q8_inv(mx)), y = q8_round(hi, q8_inv(mx));
    int sum = 0;
    for (unsigned j = 0; j < 16u; ++j)
        sum += q8_round(s_lo[grp * 16u + j], q8_inv(mx)) + q8_round(s_hi[grp * 16u + j], q8_inv(mx));
    const unsigned l0 = l;
    auto& dst = gptr<MlafQ8Block>(w.scratch)[vjmacro::woa_offset(w, head, gridDim.z, m, tid / 16u)];
    dst.q[perm_nibble(2 * l0)] = static_cast<uint8_t>(x);
    dst.q[perm_nibble(2 * l0 + 1)] = static_cast<uint8_t>(y);
    if (!l0) {
        dst.scale = q8_scale(mx);
        dst.sum = 8 * sum;
    }
#else
    (void)tid;
    auto dpp8 = [](int bits) { return __builtin_amdgcn_ds_swizzle(bits, 0x201f); };
    auto dpp4 = [](int bits) { return __builtin_amdgcn_ds_swizzle(bits, 0x101f); };
    auto dpp2 = [](int bits) { return __builtin_amdgcn_mov_dpp(bits, 0x4e, 15, 15, false); };
    auto dpp1 = [](int bits) { return __builtin_amdgcn_mov_dpp(bits, 0xb1, 15, 15, false); };
    float mx = fmaxf(fabsf(lo), fabsf(hi));
    mx = fmaxf(mx, __int_as_float(dpp8(__float_as_int(mx))));
    mx = fmaxf(mx, __int_as_float(dpp4(__float_as_int(mx))));
    mx = fmaxf(mx, __int_as_float(dpp2(__float_as_int(mx))));
    mx = fmaxf(mx, __int_as_float(dpp1(__float_as_int(mx))));
    const int x = q8_round(lo, q8_inv(mx)), y = q8_round(hi, q8_inv(mx));
    int sum = x + y;
    sum += dpp8(sum);
    sum += dpp4(sum);
    sum += dpp2(sum);
    sum += dpp1(sum);
    const unsigned t = threadIdx.x, l = t % 16u;
    auto& dst = gptr<MlafQ8Block>(w.scratch)[vjmacro::woa_offset(w, head, gridDim.z, m, t / 16u)];
    dst.q[perm_nibble(2 * l)] = static_cast<uint8_t>(x);
    dst.q[perm_nibble(2 * l + 1)] = static_cast<uint8_t>(y);
    if (!l) {
        dst.scale = q8_scale(mx);
        dst.sum = 8 * sum;
    }
#endif
}

VJ_MLAF_HD uint32_t arrive_add(VJ_MLAF_GU32* p) {
#ifdef VJ_DS41_CSA_CPU_EMU
    return __atomic_fetch_add(p, 1u, __ATOMIC_ACQ_REL);
#else
    return __hip_atomic_fetch_add(p, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#endif
}
VJ_MLAF_HD void arrive_store0(VJ_MLAF_GU32* p) {
#ifdef VJ_DS41_CSA_CPU_EMU
    __atomic_store_n(p, 0u, __ATOMIC_RELEASE);
#else
    __hip_atomic_store(p, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#endif
}
VJ_MLAF_HD void full_fence() {
#ifdef VJ_DS41_CSA_CPU_EMU
    __atomic_thread_fence(__ATOMIC_ACQ_REL);
#else
    __threadfence();
#endif
}
VJ_MLAF_HD void wg_sync() {
    __syncthreads();
}

template <bool Split>
VJ_MLAF_HD void score_kv(const float (&qr)[8], const float (&kv)[8], float scale, float& s_out) {
    float dot = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
#ifdef VJ_DS41_CSA_CPU_EMU
        if constexpr (Split) dot = fmaf(qr[k], kv[k], dot);
        else dot += qr[k] * kv[k];
#else
        dot += qr[k] * kv[k];
#endif
    }
    s_out = sum64(dot) * scale;
}


template <bool Split>
VJ_MLAF_HD float upd_sum(float sum, float l, float al) {
    return Split ? fmaf(l, al, sum) : sum + l * al;
}
template <bool Split>
VJ_MLAF_HD float upd_newmax_l(float l, float al) {
#ifdef VJ_DS41_CSA_CPU_EMU
    return Split ? fmaf(l, al, 1.0f) : l * al + 1.0f;
#else
    (void)Split;
    return l * al + 1.0f;
#endif
}
template <bool Split>
VJ_MLAF_HD float upd_newmax_acc(float a, float al, float v) {
#ifdef VJ_DS41_CSA_CPU_EMU
    return Split ? fmaf(a, al, v) : a * al + v;
#else
    (void)Split;
    return a * al + v;
#endif
}
template <bool Split>
VJ_MLAF_HD float upd_weight_acc(float w, float v, float a) {
#ifdef VJ_DS41_CSA_CPU_EMU
    return Split ? fmaf(w, v, a) : a + w * v;
#else
    (void)Split;
    return a + w * v;
#endif
}

struct alignas(16) Shared {
    float lut4[256];
    float lut2[16];
    float win_sc[256];
    float wm[4];
    float wl[4];
    // Per-wave SoA 8 x 64 lane plane.  During the KV loops it stages the
    // current row; after the loops the same bytes hold the 4-wave acc merge.
    float stage[4][512];
    uint32_t is_last;
};

VJ_MLAF_HD void stage_store(Shared& sh, uint32_t wave, uint32_t lane, const float (&kv)[8]) {
#pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) sh.stage[wave][k * 64u + lane] = kv[k];
}

// Online-softmax update reading the current row's KV from the SoA LDS plane.
// Lives in two 4-dim blocks separated by a scheduler barrier so the compiler
// interleaves it with the independent next-row score chain without exceeding
// the 48-VGPR ceiling.
template <bool Split>
VJ_MLAF_HD void stage_update(Shared& sh, uint32_t wave, uint32_t lane, float (&acc)[8],
                             float& m, float& l, float s) {
    if (s > m) {
        const float al = exp_le0(m - s);
        l = upd_newmax_l<Split>(l, al);
#pragma unroll
        for (uint32_t k = 0; k < 4u; ++k)
            acc[k] = upd_newmax_acc<Split>(acc[k], al, sh.stage[wave][k * 64u + lane]);
#ifdef VJ_DS41_CSA_CPU_EMU
        __atomic_thread_fence(__ATOMIC_RELAXED);
#else
        __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
        for (uint32_t k = 4u; k < 8u; ++k)
            acc[k] = upd_newmax_acc<Split>(acc[k], al, sh.stage[wave][k * 64u + lane]);
        m = s;
    } else {
        const float w = exp_le0(s - m);
        l += w;
#pragma unroll
        for (uint32_t k = 0; k < 4u; ++k)
            acc[k] = upd_weight_acc<Split>(w, sh.stage[wave][k * 64u + lane], acc[k]);
#ifdef VJ_DS41_CSA_CPU_EMU
        __atomic_thread_fence(__ATOMIC_RELAXED);
#else
        __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
        for (uint32_t k = 4u; k < 8u; ++k)
            acc[k] = upd_weight_acc<Split>(w, sh.stage[wave][k * 64u + lane], acc[k]);
    }
}


template <bool Split>
VJ_MLAF_HD void run_body(const vjmacro::Long& packet, uint32_t m_row, uint32_t wph, Shared& sh) {
    using namespace vjds41spec;
    using namespace vjds41verifyattn;
    const CsaSplitKvMArgs& base = packet.base;
    const MlaLatentArgs a0 = base.attn.csa;
    MlaLatentArgs a = a0;
    a.pos += m_row;
    a.qh += uint64_t(m_row) * base.attn.q_stride;
    a.oq += uint64_t(m_row) * base.attn.out_stride;
    a.sel += uint64_t(m_row) * base.attn.sel_stride;
    uint32_t cv = 0u;
    const uint32_t h0 = head0_of(a0), lh = local_heads_of(a0);
    const uint32_t nl = (a0.flags >> kMlaClearLeftShift) & kMlaClearCountMask;
    const uint32_t nr = (a0.flags >> kMlaClearRightShift) & kMlaClearCountMask;
    const uint32_t local = blockIdx.x, sp = blockIdx.y, m = m_row, tid = threadIdx.x;
    const uint32_t M = gridDim.z;
    if (!validate(a, &cv) || !(a0.flags & kMlaFlagBf16Out) || gridDim.x != lh ||
            nl > h0 || nr > a0.heads - h0 - lh || nl + nr > lh ||
            (Split && (!a0.os || wph < 2u || wph > kMaxWph || gridDim.y != wph || M > kMaxRows)) ||
            (!Split && (wph != 1u || gridDim.y != 1u))) {
        if (a0.status && blockIdx.x == 0u && (!Split || blockIdx.y == 0u) && m_row == 0u && tid == 0u)
            *gptr<uint32_t>(a0.status) = 1u;
        return;
    }
    const uint64_t undo = base.attn.undo;
    const uint32_t head = h0 + local;

    auto& lut4 = sh.lut4; auto& lut2 = sh.lut2; auto& win_sc = sh.win_sc;
    auto& wm = sh.wm; auto& wl = sh.wl;
    // Split path uses the same CsaPartial scratch as the stock pair.  Counter
    // words live just past partial_bytes(M) (host reserves +3 KiB and zeroes).
    struct Packed { uint64_t codes; uint32_t sc; };
    const auto e4 = lut4;
    const auto e2 = lut2;
    const uint32_t wave = uniform_u32(tid >> 6u), lane = tid & 63u;
    const uint32_t active_lo = a.pos >= 127u ? 0u : 127u - a.pos;
    const uint32_t n = a.n_sel < cv ? a.n_sel : cv;
    const bool short_idx = cv <= a.n_sel;
    uint32_t lo = active_lo, hi = vjds41verifyattn::kSlots + n;
    if constexpr (Split) {
        if (a.pos >= vjds41verifyattn::kSlots) {
            const uint32_t total = hi - lo;
            lo = active_lo + total * sp / wph;
            hi = active_lo + total * (sp + 1u) / wph;
        } else if (sp != 0u) {
            return;
        }
    }
    // Q load: four 64-bit vector loads (no dwordx4 VMEM in this non-GEMV kernel,
    // so the strict audit never raises the streaming-GEMV low_x4 flag).
    float qr[8];
    {
        const uint64_t qb = a.qh + uint64_t(local) * 512u * 4u + uint64_t(lane) * 32u;
#ifdef VJ_DS41_CSA_CPU_EMU
        const volatile float* qp = reinterpret_cast<const volatile float*>(uintptr_t(qb));
#else
        typedef const volatile float __attribute__((address_space(1))) GCFV;
        const GCFV* qp = reinterpret_cast<const GCFV*>(uintptr_t(qb));
#endif
#pragma unroll
        for (uint32_t k = 0; k < 8u; ++k) qr[k] = qp[k];
    }
    e4[tid] = e4m3_scaled8(tid);
    if (tid < 16u) e2[tid] = vj_csa::e2m1_dec(tid);
    win_sc[tid] = vj_csa::e8m0_dec(static_cast<uint8_t>(tid)) * 256.0f;
    wg_sync();
    const VJ_MLAF_GCI32* sel = gptr<const int32_t>(a.sel);

    float acc[8] = {};
    float m_state = -1e30f, l_state = 0.0f;

    // ---- window rows: t in [lo, min(hi,kSlots)), wave owns t % 4 == wave ----
    const uint32_t first = lo + ((wave - lo) & 3u);
    const uint32_t win_hi = Split && hi < vjds41verifyattn::kSlots ? hi : vjds41verifyattn::kSlots;
    const auto fetch_win = [&](uint32_t t) {
        const uint64_t va = window_va(a.win, undo, a.pos, m, M, t);
        const auto* row = gptr<const uint8_t>(va);
        Packed p;
#ifdef VJ_DS41_CSA_CPU_EMU
        uint64_t codes;
        __builtin_memcpy(&codes, row + lane * 8u, 8);
        p.codes = codes;
#else
        p.codes = *reinterpret_cast<const uint64_t __attribute__((address_space(1)))*>(row + lane * 8u);
#endif
        p.sc = row[512u + (lane >> 2u)];
        return p;
    };
    const auto decode_win = [&](const Packed& p, float (&kv)[8]) {
        const float scale = win_sc[p.sc];
#pragma unroll
        for (uint32_t k = 0; k < 8u; ++k)
            kv[k] = e4[(p.codes >> (8u * k)) & 255u] * scale;
    };
    if (first < win_hi) {
        float kv[8];
        float s;
        {
            const Packed p0 = fetch_win(first);
            decode_win(p0, kv);
        }
        score_kv<Split>(qr, kv, a.softmax_scale, s);
        stage_store(sh, wave, lane, kv);
        for (uint32_t t = first; ; ) {
            const uint32_t tn = t + 4u;
            const bool has = tn < win_hi;
            float s_next = 0.0f;
            if (has) {
                const Packed pn = fetch_win(tn);
                decode_win(pn, kv);
                score_kv<Split>(qr, kv, a.softmax_scale, s_next);
            }
            // Independent of the next-row score chain above: the scheduler can
            // overlap the 8 LDS KV reads/FMAs with the DPP reduction latency.
            stage_update<Split>(sh, wave, lane, acc, m_state, l_state, s);
            if (!has) break;
            stage_store(sh, wave, lane, kv);
            t = tn;
            s = s_next;
        }
    }
    // ---- compressed rows (identity selection while cv <= n_sel) ----
    constexpr uint32_t kW = vjds41verifyattn::kSlots;
    const uint32_t cmp_lo = Split && lo > kW ? lo - kW : 0u;
    const uint32_t cmp_hi = Split ? (hi > kW ? hi - kW : 0u) : n;
    const uint32_t j_start = Split ? cmp_lo + ((wave - cmp_lo) & 3u) : wave;
    {
        struct CPack { uint32_t codes; float scale; };
        const auto fetch_cmp = [&](uint32_t j, CPack& out, uint32_t& next_j) -> bool {
            while (j < cmp_hi) {
                const int32_t idx = short_idx ? int32_t(j) : int32_t(uniform_u32(uint32_t(sel[j])));
                if (idx >= 0 && uint32_t(idx) < cv) {
                    const auto* row = gptr<const uint8_t>(uint64_t(a.cmp) + uint32_t(idx) * uint64_t(a.cmp_stride));
#ifdef VJ_DS41_CSA_CPU_EMU
                    uint32_t codes;
                    __builtin_memcpy(&codes, row + lane * 4u, 4);
                    out.codes = codes;
#else
                    out.codes = *reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(row + lane * 4u);
#endif
                    out.scale = e4[row[256u + (lane >> 1u)]] * 256.0f;
                    next_j = j + 4u;
                    return true;
                }
                j += 4u;
            }
            return false;
        };
        uint32_t j = j_start;
        CPack cp;
        if (fetch_cmp(j, cp, j)) {
            float kv[8];
#pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) kv[k] = e2[(cp.codes >> (4u * k)) & 15u] * cp.scale;
            float s;
            score_kv<Split>(qr, kv, a.softmax_scale, s);
            stage_store(sh, wave, lane, kv);
            for (;;) {
                CPack np;
                const bool has = fetch_cmp(j, np, j);
                float s_next = 0.0f;
                if (has) {
#pragma unroll
                    for (uint32_t k = 0; k < 8u; ++k) kv[k] = e2[(np.codes >> (4u * k)) & 15u] * np.scale;
                    score_kv<Split>(qr, kv, a.softmax_scale, s_next);
                }
                stage_update<Split>(sh, wave, lane, acc, m_state, l_state, s);
                if (!has) break;
                stage_store(sh, wave, lane, kv);
                s = s_next;
            }
        }
    }

    // ---- 4-wave local merge (baseline partial[4][256] pair tree) ----
#pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) sh.stage[wave][k * 64u + lane] = acc[k];
    if (!lane) { wm[wave] = m_state; wl[wave] = l_state; }
    wg_sync();
    float mx = wm[0];
#pragma unroll
    for (uint32_t j = 1; j < 4u; ++j) if (wm[j] > mx) mx = wm[j];
    float alpha[4], wsum = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const float al = exp_le0(wm[j] - mx);
        alpha[j] = al;
        wsum = upd_sum<Split>(wsum, wl[j], al);
    }
    const uint32_t ml = tid >> 2u, mj = tid & 3u;
    const uint32_t i0 = (2u * mj) * 64u + ml, i1 = i0 + 64u;
    const float px = fmaf(sh.stage[1][i0], alpha[1], sh.stage[0][i0] * alpha[0]) +
                     fmaf(sh.stage[3][i0], alpha[3], sh.stage[2][i0] * alpha[2]);
    const float py = fmaf(sh.stage[1][i1], alpha[1], sh.stage[0][i1] * alpha[0]) +
                     fmaf(sh.stage[3][i1], alpha[3], sh.stage[2][i1] * alpha[2]);

    if constexpr (!Split) {
        // Stock short path: non-split wave merge divides by den and writes oq.
        const float den = wsum + exp_le0(gptr<const float>(a.sink)[head] - mx);
        float vx = vj_csa::bf16_round(px / den), vy = vj_csa::bf16_round(py / den);
        if (tid >= 224u) {
            const float angle = float(a.pos) * gptr<const float>(a.rope)[tid - 224u];
            float sn, cs, rx, ry;
            vj_csa::sincosf_local(angle, &sn, &cs);
            vj_csa::rope_pair(vx, vy, cs, sn, -1, &rx, &ry);
            vx = rx; vy = ry;
        }
        auto* out = gptr<uint32_t>(a.oq);
        const unsigned pair = uint32_t(vj_csa::f32_to_bf16(vx)) | (uint32_t(vj_csa::f32_to_bf16(vy)) << 16u);
        out[head * 256u + tid] = pair;
        emit_woa(packet.woa, head, m, pair, tid);
        const bool short_clear = base.attn.ultra_short && a.pos < vjds41verifyattn::kSlots;
        if (!short_clear) {
            for (uint32_t h = local; h < a.heads; h += lh)
                if (h < h0 || h >= h0 + lh) out[h * 256u + tid] = 0u;
        } else if (local < nl + nr) {
            const uint32_t h = (local < nl ? h0 - nl : h0 + lh - nl) + local;
            out[h * 256u + tid] = 0u;
        }
#ifndef VJ_DS41_CSA_CPU_EMU
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
        return;
    }

    // ---- split path ----
    // Stock splitkv<true> writes CsaPartial and the reducer merges; rows before
    // the 128-slot cut only use split 0 (nsp=1) and skip the round-trip here.
    float vx, vy;
    if (a.pos < vjds41verifyattn::kSlots) {
        const float den = wsum + exp_le0(gptr<const float>(a.sink)[head] - mx);
        vx = vj_csa::bf16_round(px / den);
        vy = vj_csa::bf16_round(py / den);
    } else {
        auto* gp = gptr<CsaPartial>(a.os) + partial_slot(m, lh, local, wph, sp);
        if (!tid) { gp->max = mx; gp->sum = wsum; }
        gp->acc[2u * tid] = px;
        gp->acc[2u * tid + 1u] = py;
#ifndef VJ_DS41_CSA_CPU_EMU
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
        full_fence();
        wg_sync();
        uint32_t& is_last = sh.is_last;
        VJ_MLAF_GU32* counter = gptr<uint32_t>(a.os + partial_bytes(M) + (uint64_t(m) * lh + local) * 4ull);
        if (!tid) {
            const uint32_t arrived = arrive_add(counter) + 1u;
            is_last = (arrived == wph) ? 1u : 0u;
        }
        wg_sync();
        if (!is_last) return;
        full_fence();
        wg_sync();
        if (!tid) arrive_store0(counter);

        const CsaPartial* p0 = gptr<const CsaPartial>(a.os) + partial_slot(m, lh, local, wph, 0);
        float mxg = -1e30f;
#pragma unroll 1
        for (uint32_t q = 0; q < wph; ++q)
            if (p0[q].max > mxg) mxg = p0[q].max;
        float sumg = 0.0f;
#pragma unroll 1
        for (uint32_t q = 0; q < wph; ++q)
            sumg = fmaf(p0[q].sum, exp_le0(p0[q].max - mxg), sumg);
        const float deng = sumg + exp_le0(gptr<const float>(a.sink)[head] - mxg);
        float gx = 0.0f, gy = 0.0f;
#pragma unroll 1
        for (uint32_t q = 0; q < wph; ++q) {
            const float al = exp_le0(p0[q].max - mxg);
            gx = fmaf(p0[q].acc[2u * tid], al, gx);
            gy = fmaf(p0[q].acc[2u * tid + 1u], al, gy);
        }
        vx = vj_csa::bf16_round(gx / deng);
        vy = vj_csa::bf16_round(gy / deng);
    }
    if (tid >= 224u) {
        const float angle = float(a.pos) * gptr<const float>(a.rope)[tid - 224u];
        float sn, cs, rx, ry;
        vj_csa::sincosf_local(angle, &sn, &cs);
        vj_csa::rope_pair(vx, vy, cs, sn, -1, &rx, &ry);
        vx = rx; vy = ry;
    }
    {
        auto* out = gptr<uint32_t>(a.oq);
        const unsigned pair = uint32_t(vj_csa::f32_to_bf16(vx)) | (uint32_t(vj_csa::f32_to_bf16(vy)) << 16u);
        out[head * 256u + tid] = pair;
        emit_woa(packet.woa, head, m, pair, tid);
        if (!(base.attn.ultra_short && a.pos < vjds41verifyattn::kSlots)) {
            for (uint32_t h = local; h < a.heads; h += lh)
                if (h < h0 || h >= h0 + lh) out[h * 256u + tid] = 0u;
        } else if (local < nl + nr) {
            const uint32_t h = (local < nl ? h0 - nl : h0 + lh - nl) + local;
            out[h * 256u + tid] = 0u;
        }
    }
#ifndef VJ_DS41_CSA_CPU_EMU
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
    return;
}

} // namespace vjmlaf
