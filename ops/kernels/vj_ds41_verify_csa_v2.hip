// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_WOA_CSA_V2=1: shared-KV M-token verify CSA attention.
//
// Grid = (local_heads * wph), blockDim = M * 64 (one 64-lane wave per query
// token), grid_y = grid_z = 1. Each workgroup owns one head and one contiguous
// KV split (4 fixed splits) and streams every physical KV row from HBM2 ONCE
// into a conflict-free LDS tile, scoring all M query positions in their wave's
// registers (q[8], acc[8], max/sum). This is M-fold less KV cache HBM traffic
// than the per-token verify_csa_attn_m launch. Window rows are partitioned by
// physical union index; compressed rows by the 0..511 index domain (host
// falls back to the baseline path when cmp_visible > 512). Online-softmax
// updates and the 64-lane reduction use the exact scalar order of the
// baseline kernel; the final split merge reuses the same math as split-KV.
//
// LDS (all padded / bank-conflict-free lane strides):
//   window chunk: 22 rows x (512 B codes split [2][64] u32 + 16 B scales)
//   compressed  : 22 rows x 288 B + M x 128 x 2 B multiplicity counts +
//                 128 B active mask + M int32 max-local -> union <= 11,620 B.
// All kernels stay <= 40 VGPR and 0 spills (m4/m12 single object handles M=2..12).
#ifndef VJ_CSA_V2_MAXM
#define VJ_CSA_V2_MAXM 12u
#endif
#include "ops/kernels/vj_ds41_csa_common.hpp"
#include "ops/kernels/vj_ds41_verify_attn_abi.hpp"
#include "ops/kernels/vj_ds41_verify_csa_mshared.hpp"

namespace vjcsa_v2 {
using namespace vjds41spec;
using namespace vjds41verifyattn;
using namespace vjmshared;

constexpr uint32_t kMaxM = VJ_CSA_V2_MAXM;
constexpr uint32_t kWph = 4u;
constexpr uint32_t kWinChunk = 22u;
constexpr uint32_t kCompChunk = 22u;
constexpr uint32_t kSlice = 128u;
static_assert(kWph * kSlice == 512u && kMaxM == 12u, "CSA v2 index split / M width");

#ifdef VJ_DS41_CSA_CPU_EMU
#define VJ_CSA2_HD inline
using V2Gcu32T = const uint32_t;
using V2Gci32T = const int32_t;
inline float exp_le0_v2(float x) { return (x < -87.0f) ? 0.0f : expf(x); }
inline uint32_t f2u_v2(float f) { return __builtin_bit_cast(uint32_t, f); }
inline float u2f_v2(uint32_t u) { return __builtin_bit_cast(float, u); }
inline float wave_sum64_v2(float v) {
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    v += __shfl_xor(v, 32, 64);
    return v;
}
#else
#define VJ_CSA2_HD __device__ __forceinline__
typedef __attribute__((address_space(1))) const uint32_t V2Gcu32T;
typedef __attribute__((address_space(1))) const int32_t V2Gci32T;
VJ_CSA2_HD float exp_le0_v2(float x) { return (x < -87.0f) ? 0.0f : __expf(x); }
VJ_CSA2_HD uint32_t f2u_v2(float f) { return __float_as_uint(f); }
VJ_CSA2_HD float u2f_v2(uint32_t u) { return __uint_as_float(u); }
VJ_CSA2_HD float wave_sum64_v2(float v) {
    v += u2f_v2(__builtin_amdgcn_ds_swizzle(f2u_v2(v), 0x401F));
    v += u2f_v2(__builtin_amdgcn_ds_swizzle(f2u_v2(v), 0x201F));
    v += u2f_v2(__builtin_amdgcn_ds_swizzle(f2u_v2(v), 0x101F));
    v += u2f_v2(__builtin_amdgcn_mov_dpp(f2u_v2(v), 0x4e, 15, 15, false));
    v += u2f_v2(__builtin_amdgcn_mov_dpp(f2u_v2(v), 0xb1, 15, 15, false));
    return v + __shfl_xor(v, 32, 64);
}
#endif

VJ_CSA2_HD uint32_t opaque_u32(uint32_t x) {
#ifdef VJ_DS41_CSA_CPU_EMU
    return x;
#else
    asm volatile("" : "+v"(x));
    return x;
#endif
}

VJ_CSA2_HD uint32_t gld32_v2(uint64_t va, uint32_t idx) {
    return reinterpret_cast<V2Gcu32T*>(uintptr_t(va))[idx];
}
VJ_CSA2_HD int32_t gld32i_v2(uint64_t va, uint32_t idx) {
    return reinterpret_cast<V2Gci32T*>(uintptr_t(va))[idx];
}
#ifdef VJ_DS41_CSA_CPU_EMU
VJ_CSA2_HD uint4 gld128_v2(uint64_t va, uint32_t off) {
    uint4 v;
    __builtin_memcpy(&v, reinterpret_cast<const uint8_t*>(uintptr_t(va)) + off, 16);
    return v;
}
#else
typedef __attribute__((address_space(1))) const uint4 V2Gcu128T;
VJ_CSA2_HD uint4 gld128_v2(uint64_t va, uint32_t off) {
    return *reinterpret_cast<V2Gcu128T*>(uintptr_t(va + off));
}
#endif

// Exact E2M1 decode via integer bit construction (no LDS LUT -> zero conflicts).
VJ_CSA2_HD float e2m1_v2(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t exp = 125u + ((m + 2u) >> 1u);
    const uint32_t mant = ((m >= 2u) && (m & 1u)) ? 0x00400000u : 0u;
    const uint32_t bits = (m ? ((exp << 23) | mant) : 0u) | ((c & 8u) << 28u);
    return u2f_v2(bits);
}

struct Lds {
    union {
        struct {
            uint32_t codes[kWinChunk][2][64];  // [row][half][lane], lane stride 1 word
            uint32_t scales[kWinChunk][4];     // 16 scale bytes packed per row
        } win;
        struct {
            uint32_t codes[kCompChunk][64];    // lane stride 1 word
            uint32_t scales[kCompChunk][8];    // 32 scale bytes packed per row
            uint16_t counts[kMaxM * kSlice];   // per-token multiplicity per local index
            uint8_t active[kSlice];
            int32_t max_wave[kMaxM];
        } cmp;
    };
    int32_t max_local_all;
};
static_assert(sizeof(Lds) <= 12288u, "CSA v2 LDS <= 12 KiB and bank-conflict-free");

#ifdef VJ_DS41_CSA_CPU_EMU
using V2Partial = CsaPartial;
#else
typedef __attribute__((address_space(1))) CsaPartial V2Partial;
#endif

struct RowState {
    float q[8];
    float acc[8];
    float m, l;


};

VJ_CSA2_HD void attend_window(const Lds& lds, uint32_t row, uint32_t lane, RowState& st, float scale) {
    uint32_t w0 = lds.win.codes[row][0][lane];
    uint32_t w1 = lds.win.codes[row][1][lane];
    const uint32_t sw = lds.win.scales[row][lane >> 4u];
    const uint32_t sb = (sw >> (8u * ((lane >> 2u) & 3u))) & 0xffu;
    float bs = e8m0_scaled(static_cast<uint8_t>(sb));
    float dot = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i)
        dot = fmaf(st.q[i], e4_scaled8((w0 >> (8u * i)) & 0xffu) * bs, dot);
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i)
        dot = fmaf(st.q[4u + i], e4_scaled8((w1 >> (8u * i)) & 0xffu) * bs, dot);
    const float s = wave_sum64_v2(dot) * scale;
    // Drop the first decode's live set: recompute from opaque raw words for the update.
    w0 = opaque_u32(w0);
    w1 = opaque_u32(w1);
    bs = u2f_v2(opaque_u32(f2u_v2(bs)));
    const bool nm = s > st.m;
    const float al = nm ? exp_le0_v2(st.m - s) : 1.0f;
    const float ew = nm ? 0.0f : exp_le0_v2(s - st.m);
    st.l = nm ? fmaf(st.l, al, 1.0f) : st.l + ew;
    if (nm) st.m = s;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float v0 = e4_scaled8((w0 >> (8u * i)) & 0xffu) * bs;
        const float v1 = e4_scaled8((w1 >> (8u * i)) & 0xffu) * bs;
        const float n0 = fmaf(st.acc[i], al, v0);
        const float o0 = fmaf(ew, v0, st.acc[i]);
        st.acc[i] = nm ? n0 : o0;
        const float n1 = fmaf(st.acc[4u + i], al, v1);
        const float o1 = fmaf(ew, v1, st.acc[4u + i]);
        st.acc[4u + i] = nm ? n1 : o1;
    }
}

VJ_CSA2_HD void attend_cmp(const Lds& lds, uint32_t row, uint32_t lane, RowState& st, float cm,
                           float scale) {
    uint32_t w = lds.cmp.codes[row][lane];
    const uint32_t sw = lds.cmp.scales[row][lane >> 3u];
    const uint32_t sb = (sw >> (8u * ((lane >> 1u) & 3u))) & 0xffu;
    float bs = e4_scaled8(sb) * 256.0f;
    float dot = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i)
        dot = fmaf(st.q[i], e2m1_v2((w >> (4u * i)) & 0xfu) * bs, dot);
    const float s = wave_sum64_v2(dot) * scale;
    w = opaque_u32(w);
    bs = u2f_v2(opaque_u32(f2u_v2(bs)));
    const bool nm = s > st.m;
    const float al = nm ? exp_le0_v2(st.m - s) : 1.0f;
    const float ew = nm ? 0.0f : exp_le0_v2(s - st.m);
    const float wgt = cm * ew;
    st.l = nm ? fmaf(st.l, al, cm) : st.l + wgt;
    if (nm) st.m = s;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const float v = e2m1_v2((w >> (4u * i)) & 0xfu) * bs;
        const float nv = fmaf(st.acc[i], al, cm * v);
        const float ov = fmaf(wgt, v, st.acc[i]);
        st.acc[i] = nm ? nv : ov;
    }
}

VJ_CSA2_HD bool validate_v2(const CsaAttnMArgs& ca, uint32_t M, uint32_t wph) {
    const auto& a = ca.csa;
    if (!validate(a) || !(a.flags & kMlaFlagBf16Out) || !a.os) return false;
    if (M < 2u || M > kMaxM || wph != kWph) return false;
    const uint32_t h0 = head0(a), lh = local_heads(a);
    const uint32_t nl = (a.flags >> kMlaClearLeftShift) & kMlaClearCountMask;
    const uint32_t nr = (a.flags >> kMlaClearRightShift) & kMlaClearCountMask;
    if (!lh || h0 + lh > a.heads || nl > h0 || nr > a.heads - h0 - lh || nl + nr > lh) return false;
    if (gridDim.x != lh * wph || gridDim.y != 1u || gridDim.z != 1u || blockDim.x != M * 64u) return false;
    const uint64_t posend = uint64_t(a.pos) + M;
    if (posend > 0xffffffffull || (a.pad == 0u && a.cmp_visible > 512u)) return false;
    if (a.pad != 0u && posend / a.pad > 512u) return false;
    return true;
}

VJ_CSA2_HD uint64_t window_va_v2(uint64_t win, uint64_t undo, uint32_t pos0, uint32_t M, uint32_t stride,
                                 int64_t p) {
    if (p < int64_t(pos0)) {
        const uint32_t owner = (uint32_t(p) - pos0) & (vjds41verifyattn::kSlots - 1u);
        if (owner > 0u && owner < M) return undo + uint64_t(owner) * kWinBytes;
        return win + uint64_t(uint32_t(p) & (vjds41verifyattn::kSlots - 1u)) * stride;
    }
    return win + uint64_t(uint32_t(p) & (vjds41verifyattn::kSlots - 1u)) * stride;
}

VJ_CSA2_HD void body(const CsaV2MArgs& args) {
    const auto& ca = args.attn;
    const auto& a = ca.csa;
    const uint32_t M = args.M, wph = args.wph;
    if (!validate_v2(ca, M, wph)) {
        if (a.status && blockIdx.x == 0u && threadIdx.x == 0u)
            *reinterpret_cast<csa_gu32*>(uintptr_t(a.status)) = 1u;
#ifndef VJ_DS41_CSA_CPU_EMU
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
        return;
    }
    const uint32_t tid = threadIdx.x, lane = tid & 63u;
#ifdef VJ_DS41_CSA_CPU_EMU
    const uint32_t wave = tid >> 6u;
#else
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6u);
#endif
    const uint32_t lh = local_heads(a), local = blockIdx.x / wph, sp = blockIdx.x % wph;
    const uint32_t h0 = head0(a), head = h0 + local;
    const uint32_t pos0 = a.pos;
    const uint32_t nl = (a.flags >> kMlaClearLeftShift) & kMlaClearCountMask;
    const uint32_t nr = (a.flags >> kMlaClearRightShift) & kMlaClearCountMask;

    __shared__ Lds lds;

    // Load this wave/token's Q once into registers.
    RowState st{};
    {
        const uint64_t qb = a.qh + uint64_t(wave) * ca.q_stride + uint64_t(local) * 512u * 4u + lane * 32u;
#ifdef VJ_DS41_CSA_CPU_EMU
        using GQ = const float4;
#else
        typedef __attribute__((address_space(1))) const float4 GQ;
#endif
        const GQ* q4 = reinterpret_cast<const GQ*>(uintptr_t(qb));
        const float4 q0 = q4[0], q1 = q4[1];
        st.q[0] = q0.x; st.q[1] = q0.y; st.q[2] = q0.z; st.q[3] = q0.w;
        st.q[4] = q1.x; st.q[5] = q1.y; st.q[6] = q1.z; st.q[7] = q1.w;
    }
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) st.acc[k] = 0.0f;
    st.m = -1e30f;
    st.l = 0.0f;

    // ---------------- window phase ----------------
    const int64_t p_start = pos0 >= 127u ? int64_t(pos0) - 127 : 0;
    const int64_t p_end = int64_t(pos0) + int64_t(M) - 1;
    const uint32_t nwin_union = uint32_t(p_end - p_start + 1);
    const uint32_t win_lo = nwin_union * sp / wph;
    const uint32_t win_hi = nwin_union * (sp + 1u) / wph;
    const int64_t pos_m = int64_t(pos0) + int64_t(wave);
    const int64_t lo_m = pos_m >= 127 ? pos_m - 127 : 0;
    if (win_lo < win_hi) {
#pragma unroll 1
        for (uint32_t base = win_lo; base < win_hi; base += kWinChunk) {
            const uint32_t rows = (win_hi - base < kWinChunk) ? (win_hi - base) : kWinChunk;
            const uint32_t row_off = opaque_u32(wave);
            const uint32_t lsrc = opaque_u32(lane);
#pragma unroll 1
            for (uint32_t r = row_off; r < rows; r += M) {
                const int64_t p = p_start + int64_t(base + r);
                const uint64_t va = window_va_v2(a.win, ca.undo, pos0, M, a.win_stride, p);
                if (lsrc < 32u) {
                    const uint4 v = gld128_v2(va, lsrc * 16u);
                    lds.win.codes[r][0][2u * lsrc] = v.x;
                    lds.win.codes[r][1][2u * lsrc] = v.y;
                    lds.win.codes[r][0][2u * lsrc + 1u] = v.z;
                    lds.win.codes[r][1][2u * lsrc + 1u] = v.w;
                } else if (lsrc == 32u) {
                    const uint4 v = gld128_v2(va, 512u);
                    lds.win.scales[r][0] = v.x;
                    lds.win.scales[r][1] = v.y;
                    lds.win.scales[r][2] = v.z;
                    lds.win.scales[r][3] = v.w;
                }
            }
            __syncthreads();
            if (wave < M) {
                const uint32_t lane_c = opaque_u32(lane);
#pragma unroll 1
                for (uint32_t r = 0u; r < rows; ++r) {
                    const int64_t p = p_start + int64_t(base + r);
                    if (p >= lo_m && p <= pos_m) {
                        attend_window(lds, r, lane_c, st, a.softmax_scale);
                    }
                }
            }
            __syncthreads();
        }
    }

    // ---------------- compressed phase ----------------
    for (uint32_t i = tid; i < M * kSlice; i += blockDim.x) lds.cmp.counts[i] = 0u;
    __syncthreads();
    if (wave < M && lane == 0u) {
        const uint64_t pos = uint64_t(pos0) + wave;
        const uint32_t cv = a.pad > 0u ? uint32_t((pos + 1u) / a.pad) : a.cmp_visible;
        const uint32_t n = a.n_sel < cv ? a.n_sel : cv;
        const uint64_t sel_base = a.sel + uint64_t(wave) * ca.sel_stride;
        const uint32_t slice0 = sp * kSlice;
        int32_t maxl = -1;
        // W72 VJ_DS41_SKIP_IDX_SHORT: identity selection while cv <= n_sel; never read a stale sel.
        const bool short_idx = cv <= a.n_sel;
        for (uint32_t j = 0u; j < n; ++j) {
            const int32_t idx = short_idx ? int32_t(j) : gld32i_v2(sel_base, j);
            if (idx >= 0 && uint32_t(idx) < cv) {
                const uint32_t gi = uint32_t(idx);
                if (gi >= slice0 && gi < slice0 + kSlice) {
                    const uint32_t lo = gi - slice0;
                    uint16_t& c = lds.cmp.counts[wave * kSlice + lo];
                    if (c < 65535u) ++c;
                    if (int32_t(lo) > maxl) maxl = int32_t(lo);
                }
            }
        }
        lds.cmp.max_wave[wave] = maxl;
    }
    __syncthreads();
    if (tid == 0u) {
        int32_t mx = -1;
        for (uint32_t mm = 0u; mm < M; ++mm)
            if (lds.cmp.max_wave[mm] > mx) mx = lds.cmp.max_wave[mm];
        lds.max_local_all = mx;
    }
    if (tid < kSlice) {
        uint8_t any = 0u;
        for (uint32_t mm = 0u; mm < M; ++mm) any |= (lds.cmp.counts[mm * kSlice + tid] != 0u) ? 1u : 0u;
        lds.cmp.active[tid] = any;
    }
    __syncthreads();
    if (lds.max_local_all >= 0) {
#pragma unroll 1
        for (uint32_t base = 0u; base <= uint32_t(lds.max_local_all); base += kCompChunk) {
            const uint32_t rows = (kSlice - base < kCompChunk) ? (kSlice - base) : kCompChunk;
            const uint32_t row_off = opaque_u32(wave);
            const uint32_t lsrc = opaque_u32(lane);
#pragma unroll 1
            for (uint32_t r = row_off; r < rows; r += M) {
                const uint32_t lo = base + r;
                if (lds.cmp.active[lo] && lsrc < 18u) {
                    const uint32_t gi = sp * kSlice + lo;
                    const uint64_t va = a.cmp + uint64_t(gi) * a.cmp_stride;
                    const uint4 v = gld128_v2(va, lsrc * 16u);
                    if (lsrc < 16u) {
                        lds.cmp.codes[r][4u * lsrc] = v.x;
                        lds.cmp.codes[r][4u * lsrc + 1u] = v.y;
                        lds.cmp.codes[r][4u * lsrc + 2u] = v.z;
                        lds.cmp.codes[r][4u * lsrc + 3u] = v.w;
                    } else {
                        const uint32_t s0 = 4u * (lsrc - 16u);
                        lds.cmp.scales[r][s0] = v.x;
                        lds.cmp.scales[r][s0 + 1u] = v.y;
                        lds.cmp.scales[r][s0 + 2u] = v.z;
                        lds.cmp.scales[r][s0 + 3u] = v.w;
                    }
                }
            }
            __syncthreads();
            if (wave < M) {
                const uint32_t lane_c = opaque_u32(lane);
#pragma unroll 1
                for (uint32_t r = 0u; r < rows; ++r) {
                    const uint32_t lo = base + r;
                    if (!lds.cmp.active[lo]) continue;
                    const uint16_t cnt = lds.cmp.counts[wave * kSlice + lo];
                    if (!cnt) continue;
                    attend_cmp(lds, r, lane_c, st, float(cnt), a.softmax_scale);
                }
            }
            __syncthreads();
        }
    }

    // ---------------- write per-split partial ----------------
    if (wave < M) {
        V2Partial* p = reinterpret_cast<V2Partial*>(uintptr_t(a.os)) +
                       partial_slot(wave, lh, local, wph, sp);
        if (lane == 0u) {
            p->max = st.m;
            p->sum = st.l;
        }
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) p->acc[8u * lane + k] = st.acc[k];
    }
#ifndef VJ_DS41_CSA_CPU_EMU
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __builtin_amdgcn_s_waitcnt(0);
#endif
}

VJ_CSA2_HD void reduce_body(const CsaV2MArgs& args) {
    const auto& ca = args.attn;
    const auto& a = ca.csa;
    const uint32_t m = blockIdx.z, tid = threadIdx.x, local = blockIdx.x;
    const uint32_t h0 = head0(a), lh = local_heads(a), head = h0 + local;
    const uint32_t nl = (a.flags >> kMlaClearLeftShift) & kMlaClearCountMask;
    const uint32_t nr = (a.flags >> kMlaClearRightShift) & kMlaClearCountMask;
    if (!validate(a) || !(a.flags & kMlaFlagBf16Out) || !a.os || gridDim.x != lh || gridDim.y != 1u ||
        gridDim.z > kMaxRows || blockDim.x != 256u || nl > h0 || nr > a.heads - h0 - lh ||
        nl + nr > lh || args.wph < 2u || args.wph > kMaxWph) {
        if (a.status && blockIdx.x == 0u && blockIdx.z == 0u && tid == 0u)
            *reinterpret_cast<csa_gu32*>(uintptr_t(a.status)) = 1u;
#ifndef VJ_DS41_CSA_CPU_EMU
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
        return;
    }
    __shared__ float weight[kMaxWph], den;
    const uint32_t wph = args.wph;
    const V2Partial* p = reinterpret_cast<const V2Partial*>(uintptr_t(a.os)) +
                         partial_slot(m, lh, local, wph, 0);
    if (!tid) {
        float mx = p[0].max, sum = 0.0f;
        for (uint32_t sp = 0u; sp < wph; ++sp)
            if (p[sp].max > mx) mx = p[sp].max;
        for (uint32_t sp = 0u; sp < wph; ++sp) {
            const float al = exp_le0_v2(p[sp].max - mx);
            weight[sp] = al;
            sum = fmaf(p[sp].sum, al, sum);
        }
        den = sum + exp_le0_v2(reinterpret_cast<csa_gcf32*>(uintptr_t(a.sink))[head] - mx);
    }
    __syncthreads();
    float x = 0.0f, y = 0.0f;
    for (uint32_t sp = 0u; sp < wph; ++sp) {
        x = fmaf(p[sp].acc[2u * tid], weight[sp], x);
        y = fmaf(p[sp].acc[2u * tid + 1u], weight[sp], y);
    }
    x = vj_csa::bf16_round(x / den);
    y = vj_csa::bf16_round(y / den);
    if (tid >= 224u) {
        const float angle = float(a.pos + m) * reinterpret_cast<csa_gcf32*>(uintptr_t(a.rope))[tid - 224u];
        float sn, cs, rx, ry;
        vj_csa::sincosf_local(angle, &sn, &cs);
        vj_csa::rope_pair(x, y, cs, sn, -1, &rx, &ry);
        x = rx; y = ry;
    }
    auto* out = reinterpret_cast<csa_gu32*>(uintptr_t(a.oq + uint64_t(m) * ca.out_stride));
    out[head * 256u + tid] = uint32_t(vj_csa::f32_to_bf16(x)) | (uint32_t(vj_csa::f32_to_bf16(y)) << 16u);
#ifndef VJ_DS41_CSA_CPU_EMU
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
    const uint32_t pos = a.pos + m;
    if (!(ca.ultra_short && pos < vjds41verifyattn::kSlots)) {
        for (uint32_t h = local; h < a.heads; h += lh)
            if (h < h0 || h >= h0 + lh) {
                out[h * 256u + tid] = 0u;
#ifndef VJ_DS41_CSA_CPU_EMU
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
            }
    } else if (local < nl + nr) {
        const uint32_t h = (local < nl ? h0 - nl : h0 + lh - nl) + local;
        out[h * 256u + tid] = 0u;
#ifndef VJ_DS41_CSA_CPU_EMU
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
    }
#ifndef VJ_DS41_CSA_CPU_EMU
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __builtin_amdgcn_s_waitcnt(0);
#endif
}
}  // namespace vjcsa_v2

#ifndef VJ_DS41_CSA_CPU_EMU
extern "C" __global__ __launch_bounds__(768, 2)
void vj_ds41_verify_csa_v2(vjds41verifyattn::CsaV2MArgs args) {
    vjcsa_v2::body(args);
    asm volatile("s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)" ::: "memory");
}
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_verify_csa_v2_reduce(vjds41verifyattn::CsaV2MArgs args) {
    vjcsa_v2::reduce_body(args);
    asm volatile("s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)" ::: "memory");
}
#else
extern "C" void vj_ds41_verify_csa_v2(vjds41verifyattn::CsaV2MArgs args) { vjcsa_v2::body(args); }
extern "C" void vj_ds41_verify_csa_v2_reduce(vjds41verifyattn::CsaV2MArgs args) { vjcsa_v2::reduce_body(args); }
#endif
