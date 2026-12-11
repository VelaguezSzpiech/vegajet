// SPDX-License-Identifier: AGPL-3.0-only
// Straight-line persistent M-token verify super-kernels (M = 1..12) for gfx906.
// Eliminates the while(pc) bytecode interpreter and mid-block buffer_wbinvl1 wipes:
//   - 4-SGPR MUBUF dwordx4 weight streaming (LDS=0)
//   - Weight-once M-token register tiling + deduplicated MoE expert-union across M tokens
//   - glc=1 L2-coherent handoffs (zero stale-L1D race across WGs)
//   - Strictly <= 64 VGPRs, 0 SGPR spills, 0 B private spill, < 24 KB .text, lds_dword=0.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "ops/kernels/vj_vm_straight_desc.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_math.hpp"
#include "ops/kernels/vj_vm_router.hpp"
#include "ops/kernels/vj_vm_ar.hpp"

namespace {
using namespace vegajet::vm;
namespace vmm = vegajet::vmmath;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kMaxM = 12;

__device__ __forceinline__ float f16(uint16_t x) { return __half2float(__ushort_as_half(x)); }
__device__ __forceinline__ int32_t dot4(uint32_t a, uint32_t b, int32_t c = 0) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ int32_t dot8(uint32_t a, uint32_t b, int32_t c = 0) {
    return __builtin_amdgcn_sdot8(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ uint4 perm_x16_for_w4(uint4 x) {
    return make_uint4(
        __builtin_amdgcn_perm(x.y, x.x, 0x06040200u),
        __builtin_amdgcn_perm(x.y, x.x, 0x07050301u),
        __builtin_amdgcn_perm(x.w, x.z, 0x06040200u),
        __builtin_amdgcn_perm(x.w, x.z, 0x07050301u));
}
// Bit-exact signed-4bit x Q8 dot product via unsigned-shift identity: s4 = (s4 ^ 8) - 8 (ZERO v_mul_lo_u32, ZERO loops!)
// Caller passes u = {wv.x ^ 0x88888888u, ...} (amortized across bm tokens!) and xsum8 = 8 * sum(x[0..31]).
__device__ __forceinline__ uint4 xor8_w4(uint4 wv) {
    return make_uint4(wv.x ^ 0x88888888u, wv.y ^ 0x88888888u, wv.z ^ 0x88888888u, wv.w ^ 0x88888888u);
}
__device__ __forceinline__ int32_t dot32_u4_a8_ptr(uint4 u, const uint4* xp, int32_t xsum8) {
    const uint4 xa = xp[0];
    int32_t dp = dot4(u.x & 0x0F0F0F0Fu, xa.x, -xsum8);
    dp = dot4((u.x >> 4) & 0x0F0F0F0Fu, xa.y, dp);
    dp = dot4(u.y & 0x0F0F0F0Fu, xa.z, dp);
    dp = dot4((u.y >> 4) & 0x0F0F0F0Fu, xa.w, dp);
    const uint4 xb = xp[1];
    dp = dot4(u.z & 0x0F0F0F0Fu, xb.x, dp);
    dp = dot4((u.z >> 4) & 0x0F0F0F0Fu, xb.y, dp);
    dp = dot4(u.w & 0x0F0F0F0Fu, xb.z, dp);
    dp = dot4((u.w >> 4) & 0x0F0F0F0Fu, xb.w, dp);
    return dp;
}
__device__ __attribute__((noinline)) void perm_sum_lds_w4(uint4* p, int32_t* xsum, uint32_t n_blk) {
    const uint32_t t = threadIdx.x;
    for (uint32_t b = t; b < n_blk; b += kThreads) {
        const uint4 x0 = p[b * 2u], x1 = p[b * 2u + 1u];
        int32_t s = dot4(0x01010101u, x0.x);
        s = dot4(0x01010101u, x0.y, s); s = dot4(0x01010101u, x0.z, s); s = dot4(0x01010101u, x0.w, s);
        s = dot4(0x01010101u, x1.x, s); s = dot4(0x01010101u, x1.y, s); s = dot4(0x01010101u, x1.z, s);
        s = dot4(0x01010101u, x1.w, s);
        xsum[b] = s << 3;
        p[b * 2u] = perm_x16_for_w4(x0);
        p[b * 2u + 1u] = perm_x16_for_w4(x1);
    }
    __syncthreads();
}
template <int P> __device__ __forceinline__ float swz32(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), P));
}
__device__ __forceinline__ float warp32_sum(float x) {
    x += swz32<0x401F>(x); x += swz32<0x201F>(x);
    x += swz32<0x101F>(x); x += swz32<0x081F>(x);
    return x + swz32<0x041F>(x);
}
__device__ __forceinline__ float warp32_max(float x) {
    x = fmaxf(x, swz32<0x401F>(x)); x = fmaxf(x, swz32<0x201F>(x));
    x = fmaxf(x, swz32<0x101F>(x)); x = fmaxf(x, swz32<0x081F>(x));
    return fmaxf(x, swz32<0x041F>(x));
}
__device__ __forceinline__ float wave64_max_dpp(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x114, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x118, 0xF, 0xF, false)));
    const float m0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 15));
    const float m1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 31));
    const float m2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 47));
    const float m3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 63));
    return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}
__device__ __forceinline__ float wave_sum(float x) {
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xB1, 0xF, 0xF, true));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4E, 0xF, 0xF, true));
    x += swz32<0x101F>(x);
    x += swz32<0x201F>(x);
    x += swz32<0x401F>(x);
    x += __shfl_xor(x, 32, 64);
    return x;
}

__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_srd(uint64_t va) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    const uint64_t u = (static_cast<uint64_t>(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF, 0x00027000);
}
__device__ __forceinline__ uint4 mubuf_x4_nt(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, 0, 3));
}
__device__ __forceinline__ uint4 mubuf_x4_cached(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, 0, 0));
}
__device__ __forceinline__ uint4 mubuf_x4_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, 0, 1));
}
__device__ __forceinline__ float mubuf_f32_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff) {
    return __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rsrc, voff, 0, 1));
}
__device__ __forceinline__ float mubuf_f32_cached(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff) {
    return __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rsrc, voff, 0, 0));
}
__device__ __forceinline__ float4 mubuf_f32x4_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff) {
    return __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, 0, 1));
}
__device__ __forceinline__ float4 mubuf_f32x4_nt(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff) {
    return __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, 0, 3));
}

template <typename T>
using GPtr = T __attribute__((address_space(1)))*;
template <typename T>
using LPtr = T __attribute__((address_space(3)))*;
template <typename T>
__device__ __forceinline__ GPtr<T> as_gptr(uint64_t va) {
    return reinterpret_cast<GPtr<T>>(va);
}

__device__ __forceinline__ void quant_q8_32(uint32_t blk, uint32_t col, uint32_t cols, float v,
                                            int8_t* q, float* sc, uint32_t sub) {
    const float mx = warp32_max(fabsf(v));
    const float d = mx * (1.0f / 127.0f);
    const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv))))));
    const uint32_t b1 = __shfl_down(b0, 1, 32);
    const uint32_t b2 = __shfl_down(b0, 2, 32);
    const uint32_t b3 = __shfl_down(b0, 3, 32);
    if ((sub & 3u) == 0u && col < cols) {
        reinterpret_cast<uint32_t*>(q)[col >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (sub == 0u) sc[blk] = d;
}

#if VJ_DENSE_W4
// Quantize 32 floats directly into W4-permuted byte order ([0,2,4,6],[1,3,5,7],[8,10,12,14],[9,11,13,15])!
// Zero extra instructions; eliminates 20,280 redundant perm_x16_for_w4() calls in hc_down!
__device__ __forceinline__ void quant_q8_32_w4(uint32_t blk, uint32_t col, uint32_t cols, float v,
                                               int8_t* q, float* sc, uint32_t sub) {
    const float mx = warp32_max(fabsf(v));
    const float d = mx * (1.0f / 127.0f);
    const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv))))));
    const uint32_t b1 = __shfl_down(b0, 2, 32);
    const uint32_t b2 = __shfl_down(b0, 4, 32);
    const uint32_t b3 = __shfl_down(b0, 6, 32);
    if ((sub & 6u) == 0u && col < cols) {
        reinterpret_cast<uint32_t*>(q)[((col >> 3) << 1) | (sub & 1u)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (sub == 0u) sc[blk] = d;
}
#endif

__device__ __forceinline__ void quant_sub4_32(uint32_t blk, uint32_t col, uint32_t cols, float v,
                                              uint8_t* q, float* sc, uint32_t sub) {
    const float mx = warp32_max(fabsf(v));
    const float d = mx / 7.0f;
    const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
    int32_t c = (col < cols) ? static_cast<int32_t>(__float2int_rn(v * inv)) : 0;
    c = max(-7, min(7, c));
    const int32_t sum = static_cast<int32_t>(warp32_sum(static_cast<float>(c)));
    const uint32_t nib = static_cast<uint32_t>(c) & 0xfu;
    const uint32_t hi = __shfl_down(nib, 1, 32);
    if ((sub & 1u) == 0u) q[blk * 16u + (sub >> 1)] = static_cast<uint8_t>(nib | (hi << 4));
    if (sub == 0u) { sc[blk * 2u] = d; sc[blk * 2u + 1u] = d * static_cast<float>(sum); }
}

__device__ __forceinline__ uint32_t ld_u32_glc(GPtr<const uint32_t> p) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc\ns_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint2 ld_u32x2_glc(GPtr<const uint2> p) {
    uint2 v;
    asm volatile("global_load_dwordx2 %0, %1, off glc\ns_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_u32_glc(GPtr<uint32_t> p, uint32_t v) {
    asm volatile("global_store_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" :: "v"(p), "v"(v) : "memory");
}

// Wait-free L2 tile-flag barrier in bar_base slots 2..9 (offsets 256..1279 B = 256 uint32_t flags).
// ZERO atomic contention; only active producers [0..lim) post and are polled!
// Tag = (sense << 4) | (phase & 0xFu): strictly monotonic across phases (1..15) and steps (sense >= 1).
__device__ __forceinline__ uint32_t fresh_tid() {
    uint32_t t = threadIdx.x;
    asm volatile("" : "+v"(t));
    return t;
}

__device__ __forceinline__ uint32_t tree_parent(uint32_t tk, uint32_t m) {
    if (tk == 1u) return 0u;
    if (tk == 2u) return (m <= 2u) ? 0u : (m - 2u);
    if (tk == 3u) return (m - 1u) >> 1;
    return m - 1u;
}
__device__ __forceinline__ uint32_t tree_depth(uint32_t tk, uint32_t m) {
    if (tk == 0u || m == 0u) return m;
    if (tk == 1u) return 1u;
    return (m <= 2u) ? 1u : 2u;
}
__device__ __forceinline__ uint32_t tree_mask(uint32_t tk, uint32_t m) {
    if (tk == 0u) return (1u << (m + 1u)) - 1u;
    if (m == 0u) return 1u;
    if (tk == 1u || m <= 2u) return 1u | (1u << m);
    const uint32_t p = (tk == 2u) ? (m - 2u) : ((m - 1u) >> 1);
    return 1u | (1u << p) | (1u << m);
}

__device__ __attribute__((noinline)) void tile_flag_sync(
    uint64_t bar_base, uint32_t wg, uint32_t n_prod, uint32_t nwg,
    uint32_t sense, uint32_t phase, uint32_t* status) {
    const uint32_t tid = fresh_tid();
#ifdef VJ_VERIFY_SUBPROF
    const uint64_t t_b0 = __builtin_expect((wg | tid) == 0u, 0) ? __builtin_amdgcn_s_memrealtime() : 0ull;
#endif
    const uint32_t tag = (sense << 4) | (phase & 0xFu);
    const uint32_t lim = (n_prod < nwg) ? n_prod : nwg;
    if (wg < lim) {
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        __syncthreads();
        if (tid == 0u) st_u32_glc(as_gptr<uint32_t>(bar_base) + 64u + wg, tag);
    }
    if (tid < lim) {
        GPtr<const uint32_t> fp = as_gptr<const uint32_t>(bar_base) + 64u + tid;
        uint32_t spin = 0u;
        #pragma nounroll
        while (spin < 5000000u && static_cast<int32_t>(ld_u32_glc(fp) - tag) < 0) {
            __builtin_amdgcn_s_sleep(1);
            ++spin;
        }
        if (spin == 5000000u && status) atomicOr(status, 2u);
    }
    __syncthreads();
#ifdef VJ_VERIFY_SUBPROF
    if (__builtin_expect(((wg) | (tid)) == 0u, 0)) {
        const uint64_t t_b1 = __builtin_amdgcn_s_memrealtime();
        const uint32_t dt = static_cast<uint32_t>(t_b1 - t_b0);
        GPtr<uint64_t> prof = as_gptr<uint64_t>(bar_base + 128ull);
        prof[phase & 15u] = (static_cast<uint64_t>(dt) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(t_b1));
        prof[14u] = (phase == 1u) ? static_cast<uint64_t>(dt) : (prof[14u] + static_cast<uint64_t>(dt));
    }
#endif
}

__device__ __attribute__((noinline)) uint32_t ar_tile_hcpost_ss_verify_m(
    uint64_t ar_desc_va, uint64_t hc_buf_va, uint64_t inj_va, uint64_t bar_base,
    uint32_t hc_li, uint32_t cols_M, uint32_t phase_flags, uint32_t sense,
    uint32_t* status);
__device__ __attribute__((noinline)) void hc_post_verify_m(
    uint64_t hc_buf_va, uint64_t mo_va, uint64_t inj_va,
    uint32_t hc, uint32_t cols, uint32_t li_stride,
    uint32_t M, uint32_t wg, uint32_t nwg);
__device__ __attribute__((noinline)) void hc_post_ss_verify_m(
    uint64_t hc_buf_va, uint64_t mo_va, uint64_t inj_va, uint64_t ss_va,
    uint32_t hc_li, uint32_t cols_M, uint32_t wg, uint32_t nwg);

#ifdef VJ_VERIFY_SUBPROF
static __device__ __attribute__((noinline)) void vprof_bar_ts(uint64_t bar_base, uint32_t idx, uint32_t wg, uint32_t tid) {
    if (__builtin_expect((wg | tid) == 0u, 0))
        as_gptr<uint64_t>(bar_base + 128ull)[idx] = __builtin_amdgcn_s_memrealtime();
}
static __device__ __attribute__((noinline)) void vprof_bar_u64(uint64_t bar_base, uint32_t idx, uint32_t val, uint32_t wg, uint32_t tid) {
    if (__builtin_expect((wg | tid) == 0u, 0))
        as_gptr<uint64_t>(bar_base + 128ull)[idx] = static_cast<uint64_t>(val);
}
#define VJ_VPROF_BAR(bar_va_ptr, idx, wg, tid) vprof_bar_ts(*(bar_va_ptr), (idx), (wg), (tid))
#define VJ_VPROF_BAR_U64(bar_va_ptr, idx, val, wg, tid) vprof_bar_u64(*(bar_va_ptr), (idx), static_cast<uint32_t>(val), (wg), (tid))
#else
#define VJ_VPROF_BAR(bar_va_ptr, idx, wg, tid) do {} while (0)
#define VJ_VPROF_BAR_U64(bar_va_ptr, idx, val, wg, tid) do {} while (0)
#endif

}  // namespace

// ============================================================================
// Straight-Line M-Token MoE TP Verify Super-Kernel (M = 1..12, 240 WGs, 4 WGs/CU)
//   Replaces all 40 bytecode-interpreter MoE verify launches:
//   Phase 1: Weight-once M-token Router || Shared Gate || Shared Gate+Up -> Q8(xq/xs)
//   Phase 2: Register-resident Wave64 Top-K + Unique-Expert Deduplication (0 barriers)
//   Phase 3: Deduplicated Weight-Once Expert Gate+Up -> SiLU*Up -> Sub4(eq/es)
//   Phase 4: Deduplicated Weight-Once Expert Down + Shared Down -> fo[M, d]
//   Phase 5: Single M-token BAR0 AllReduce + Fused HcPost -> hc_buf[M, hc, d]
// ============================================================================
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_moe_tp_verify_straight(const MoeStraightDesc* __restrict__ d,
                                  uint32_t M,
                                  uint32_t sense_cfg,
                                  uint32_t* __restrict__ status) {
    const bool write_next_ss = (sense_cfg & 0x40000000u) != 0u;
    const uint32_t sense = sense_cfg & 0x07ffffffu;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    const uint32_t cols = d->d, nb_d = cols >> 5;
    const uint32_t nb_ff = (d->ff_local + 31u) >> 5;
    const uint32_t nb_sh = d->sh_ff >> 5;
    const uint32_t top_k = d->top_k;
    const uint32_t experts = d->experts;
    VJ_VPROF_BAR(&d->bar_base, 0u, wg, tid);

    // 12 KiB LDS pool (<= 16 KiB/WG -> 4 WGs/CU = 240 WGs = 16 waves/CU!)
    __shared__ alignas(16) uint8_t s_pool[12288];
#if VJ_DENSE_W4
    __shared__ int32_t s_xsum_p[256];  // 1024 B (reused by Phase 1 sh_gu & Phase 4 sh_down -> total 13 KiB <= 16 KiB!)
#endif
    // Persistent tail in s_pool for unique-expert table (only ~2.7 KiB):
    //   [9216..9728):   s_ueid[128]   (512 B)
    //   [9728..9856):   s_cnt[128]    (128 B)
    //   [9856..11392):  s_mk[128][12] (1536 B)
    //   [11392..11904): s_wts[128]    (512 B, indexed by mk = m*top_k + j)
    //   [11904..11912): s_nu, s_ovf   (8 B)
    //   [11920..12176): s_emap[256]   (256 B, O(1) expert dedup table)
    constexpr uint32_t kMaxUnique = 128u;
    auto* s_ueid = reinterpret_cast<uint32_t*>(s_pool + 9216u);
    auto* s_cnt  = reinterpret_cast<uint8_t*>(s_pool + 9728u);
    auto* s_mk   = reinterpret_cast<uint8_t*>(s_pool + 9856u);  // [u * kMaxM + c]
    auto* s_wts  = reinterpret_cast<float*>(s_pool + 11392u);
    auto* s_meta = reinterpret_cast<uint32_t*>(s_pool + 11904u);
    auto* s_emap = s_pool + 11920u;

    // Ensure L1D sees batch_values written by preceding GDN/GQA launch.
    asm volatile("buffer_wbinvl1" ::: "memory");

    // ---- Phase 1: Router + Shared Gate + Shared Expert Gate+Up (M-token weight-once!) ----
    {
        const uint32_t rtr_wgs = (experts + 1u) >> 1;
        const bool sh_4row = (d->sh_ff > 0u) && (rtr_wgs + (d->shg_w ? 1u : 0u) + ((d->sh_ff + 3u) >> 2) <= nwg);
        const uint32_t sh_tiles = (d->sh_ff > 0u) ? (sh_4row ? ((d->sh_ff + 3u) >> 2) : ((d->sh_ff + 7u) >> 3)) : 0u;
        const uint32_t rtr_wg0 = sh_tiles;
        const uint32_t shg_wg = rtr_wg0 + rtr_wgs;
        const uint32_t p1_active = shg_wg + (d->shg_w ? 1u : 0u);

        if (wg >= rtr_wg0 && wg < p1_active) {
            const __amdgpu_buffer_rsrc_t srd_xf = make_srd(d->fcur);
            const uint32_t c4n = cols >> 2;
            auto* s_part = reinterpret_cast<float*>(s_pool + 8192u);  // 64 B
            if (wg < shg_wg) {
                const uint32_t rwg = wg - rtr_wg0;
                const __amdgpu_buffer_rsrc_t srd_rw = make_srd(d->rtr_w);
                GPtr<const float> rb = d->rtr_b ? as_gptr<const float>(d->rtr_b) : nullptr;
                GPtr<float> lg = as_gptr<float>(d->rtr_lg);
                const uint32_t half_w = wave >> 1, local_t = tid & 127u;
                for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
                    const uint32_t bm = (M - m0 < 4u) ? (M - m0) : 4u;
                    const uint32_t r_base = rwg * 2u;
                    const uint32_t r = r_base + half_w;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    if (r < experts) {
                        if ((d->router_flags & 0x00c00000u) != 0u) {
                            const bool is_bf16 = (d->router_flags & 0x00400000u) != 0u;
                            const uint32_t c8n = cols >> 3;
                            const uint32_t roff = r * (cols << 1);
                            for (uint32_t c8 = local_t; c8 < c8n; c8 += 128u) {
                                const uint4 w16 = mubuf_x4_nt(srd_rw, roff + (c8 << 4));
                                float2 w01, w23, w45, w67;
                                if (is_bf16) {
                                    w01 = make_float2(__uint_as_float(w16.x << 16), __uint_as_float(w16.x & 0xFFFF0000u));
                                    w23 = make_float2(__uint_as_float(w16.y << 16), __uint_as_float(w16.y & 0xFFFF0000u));
                                    w45 = make_float2(__uint_as_float(w16.z << 16), __uint_as_float(w16.z & 0xFFFF0000u));
                                    w67 = make_float2(__uint_as_float(w16.w << 16), __uint_as_float(w16.w & 0xFFFF0000u));
                                } else {
                                    w01 = __half22float2(*reinterpret_cast<const __half2*>(&w16.x));
                                    w23 = __half22float2(*reinterpret_cast<const __half2*>(&w16.y));
                                    w45 = __half22float2(*reinterpret_cast<const __half2*>(&w16.z));
                                    w67 = __half22float2(*reinterpret_cast<const __half2*>(&w16.w));
                                }
                                for (uint32_t dm = 0u; dm < bm; ++dm) {
                                    const uint32_t xbase = ((m0 + dm) * c4n + (c8 << 1)) << 4;
                                    const float4 xv0 = __builtin_bit_cast(float4, mubuf_x4_cached(srd_xf, xbase));
                                    const float4 xv1 = __builtin_bit_cast(float4, mubuf_x4_cached(srd_xf, xbase + 16u));
                                    float acc = fmaf(w01.x, xv0.x, fmaf(w01.y, xv0.y, fmaf(w23.x, xv0.z, w23.y * xv0.w)));
                                    acc = fmaf(w45.x, xv1.x, fmaf(w45.y, xv1.y, fmaf(w67.x, xv1.z, fmaf(w67.y, xv1.w, acc))));
                                    if (dm == 0u) a0 += acc; else if (dm == 1u) a1 += acc; else if (dm == 2u) a2 += acc; else a3 += acc;
                                }
                            }
                        } else {
                            const uint32_t roff = r * (cols << 2);
                            for (uint32_t c = local_t; c < c4n; c += 128u) {
                                const float4 wv = mubuf_f32x4_nt(srd_rw, roff + (c << 4));
                                for (uint32_t dm = 0u; dm < bm; ++dm) {
                                    const float4 xv = __builtin_bit_cast(float4, mubuf_x4_cached(srd_xf, ((m0 + dm) * c4n + c) << 4));
                                    float acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, wv.w * xv.w)));
                                    if (dm == 0u) a0 += acc; else if (dm == 1u) a1 += acc; else if (dm == 2u) a2 += acc; else a3 += acc;
                                }
                            }
                        }
                        a0 = wave_sum(a0); a1 = wave_sum(a1); a2 = wave_sum(a2); a3 = wave_sum(a3);
                    }
                    if (lane == 0u) {
                        s_part[wave * 4u + 0u] = a0; s_part[wave * 4u + 1u] = a1;
                        s_part[wave * 4u + 2u] = a2; s_part[wave * 4u + 3u] = a3;
                    }
                    __syncthreads();
                    if (tid < 8u) {
                        const uint32_t slot = tid >> 2, dm = tid & 3u;
                        const uint32_t rr = r_base + slot;
                        if (dm < bm && rr < experts) {
                            const float v = s_part[(slot * 2u) * 4u + dm] + s_part[(slot * 2u + 1u) * 4u + dm];
                            lg[(m0 + dm) * experts + rr] = v + (rb ? rb[rr] : 0.0f);
                        }
                    }
                    __syncthreads();
                }
            } else if (d->shg_w && wg == shg_wg) {
                const __amdgpu_buffer_rsrc_t srd_sw = make_srd(d->shg_w);
                GPtr<float> shw = as_gptr<float>(d->sh_wt);
                for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
                    const uint32_t bm = (M - m0 < 4u) ? (M - m0) : 4u;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    for (uint32_t c = tid; c < c4n; c += kThreads) {
                        const float4 wv = mubuf_f32x4_nt(srd_sw, c << 4);
                        for (uint32_t dm = 0u; dm < bm; ++dm) {
                            const float4 xv = __builtin_bit_cast(float4, mubuf_x4_cached(srd_xf, ((m0 + dm) * c4n + c) << 4));
                            float acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, wv.w * xv.w)));
                            if (dm == 0u) a0 += acc; else if (dm == 1u) a1 += acc; else if (dm == 2u) a2 += acc; else a3 += acc;
                        }
                    }
                    a0 = wave_sum(a0); a1 = wave_sum(a1); a2 = wave_sum(a2); a3 = wave_sum(a3);
                    if (lane == 0u) {
                        s_part[wave * 4u + 0u] = a0; s_part[wave * 4u + 1u] = a1;
                        s_part[wave * 4u + 2u] = a2; s_part[wave * 4u + 3u] = a3;
                    }
                    __syncthreads();
                    if (tid < bm) {
                        const float z = s_part[tid] + s_part[4u + tid] + s_part[8u + tid] + s_part[12u + tid];
                        shw[m0 + tid] = 1.0f / (1.0f + __expf(-z));
                    }
                    __syncthreads();
                }
            }
        } else if (wg < sh_tiles) {
            // Shared Expert Gate+Up -> SiLU*Up -> F32 sh_tmp (dispatched FIRST on wg 0..sh_tiles-1!)
            const __amdgpu_buffer_rsrc_t srd_xf = make_srd(d->fcur);
            const __amdgpu_buffer_rsrc_t srd_sg = make_srd(d->sg_w);
            const __amdgpu_buffer_rsrc_t srd_su = make_srd(d->su_w);
            GPtr<const uint16_t> sgs = as_gptr<const uint16_t>(d->sg_s);
            GPtr<const uint16_t> sus = as_gptr<const uint16_t>(d->su_s);
            auto* sm_xq_b = reinterpret_cast<int8_t*>(s_pool);        // 4 * 2048 = 8192 B (for bm <= 4)
            auto* sm_xd   = reinterpret_cast<float*>(s_pool + 8192u); // 4 * 256  = 1024 B
            const uint32_t sh_tile = wg;
            const uint32_t r = sh_4row ? (sh_tile * 4u + wave) : (sh_tile * 8u + hw);
            const uint32_t sh_t = sh_4row ? lane : sub;
            const uint32_t sh_stride = sh_4row ? 64u : 32u;
            // Quantize M tokens in chunks of 4 into LDS, stream sg_w & su_w ONCE per chunk!
            for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
                const uint32_t bm = (M - m0 < 4u) ? (M - m0) : 4u;
                for (uint32_t dm = 0u; dm < bm; ++dm) {
                    const uint32_t m = m0 + dm;
                    for (uint32_t b = hw; b < nb_d; b += 8u) {
                        const uint32_t c = b * 32u + sub;
                        const float v = (c < cols) ? mubuf_f32_cached(srd_xf, (m * cols + c) << 2) : 0.0f;
                        quant_q8_32(b, c, cols, v, sm_xq_b + dm * cols, sm_xd + dm * nb_d, sub);
                    }
                }
                __syncthreads();
                uint4* sm_xq = reinterpret_cast<uint4*>(sm_xq_b);
#if VJ_DENSE_W4
                perm_sum_lds_w4(sm_xq, s_xsum_p, bm * nb_d);
#endif
                float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
                float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
                if (r < d->sh_ff) {
                    const uint32_t n16 = cols >> 4;
#if VJ_DENSE_W4
                    const uint32_t roff = r * (cols >> 1);
                    for (uint32_t b = sh_t; b < nb_d; b += sh_stride) {
                        const uint4 ug = xor8_w4(mubuf_x4_nt(srd_sg, roff + (b << 4)));
                        const uint4 uu = xor8_w4(mubuf_x4_nt(srd_su, roff + (b << 4)));
                        const float gs = f16(sgs[static_cast<uint64_t>(r) * nb_d + b]);
                        const float us = f16(sus[static_cast<uint64_t>(r) * nb_d + b]);
                        for (uint32_t dm = 0u; dm < bm; ++dm) {
                            const uint32_t bi = dm * nb_d + b;
                            const float xs = sm_xd[bi];
                            const float pg = static_cast<float>(dot32_u4_a8_ptr(ug, &sm_xq[bi * 2u], s_xsum_p[bi])) * (gs * xs);
                            const float pu = static_cast<float>(dot32_u4_a8_ptr(uu, &sm_xq[bi * 2u], s_xsum_p[bi])) * (us * xs);
                            if (dm == 0u) { ag0 += pg; au0 += pu; }
                            else if (dm == 1u) { ag1 += pg; au1 += pu; }
                            else if (dm == 2u) { ag2 += pg; au2 += pu; }
                            else { ag3 += pg; au3 += pu; }
                        }
                    }
#else
                    const uint32_t roff = r * cols;
                    for (uint32_t t = sh_t; t < n16; t += sh_stride) {
                        const uint4 wg0 = mubuf_x4_nt(srd_sg, roff + (t << 4));
                        const uint4 wu0 = mubuf_x4_nt(srd_su, roff + (t << 4));
                        const uint32_t b = t >> 1;
                        const float gs = f16(sgs[static_cast<uint64_t>(r) * nb_d + b]);
                        const float us = f16(sus[static_cast<uint64_t>(r) * nb_d + b]);
                        for (uint32_t dm = 0u; dm < bm; ++dm) {
                            const uint4 x0 = sm_xq[dm * n16 + t];
                            const float xs = sm_xd[dm * nb_d + b];
                            int32_t dg = dot4(wg0.x, x0.x); dg = dot4(wg0.y, x0.y, dg); dg = dot4(wg0.z, x0.z, dg); dg = dot4(wg0.w, x0.w, dg);
                            int32_t du = dot4(wu0.x, x0.x); du = dot4(wu0.y, x0.y, du); du = dot4(wu0.z, x0.z, du); du = dot4(wu0.w, x0.w, du);
                            const float pg = static_cast<float>(dg) * (gs * xs);
                            const float pu = static_cast<float>(du) * (us * xs);
                            if (dm == 0u) { ag0 += pg; au0 += pu; }
                            else if (dm == 1u) { ag1 += pg; au1 += pu; }
                            else if (dm == 2u) { ag2 += pg; au2 += pu; }
                            else { ag3 += pg; au3 += pu; }
                        }
                    }
#endif
                }
                GPtr<float> sh_tmp = as_gptr<float>(d->fo);
                for (uint32_t dm = 0u; dm < bm; ++dm) {
                    float ag = (dm == 0u) ? ag0 : (dm == 1u) ? ag1 : (dm == 2u) ? ag2 : ag3;
                    float au = (dm == 0u) ? au0 : (dm == 1u) ? au1 : (dm == 2u) ? au2 : au3;
                    ag = sh_4row ? wave_sum(ag) : warp32_sum(ag);
                    au = sh_4row ? wave_sum(au) : warp32_sum(au);
                    if (sh_t == 0u && r < d->sh_ff) {
                        sh_tmp[(m0 + dm) * d->sh_ff + r] = (ag / (1.0f + __expf(-ag))) * au;
                    }
                }
                __syncthreads();
            }
        }
        tile_flag_sync(d->bar_base, wg, p1_active, nwg, sense, 1u, status);
    }

    // ---- Phase 2: Register-Resident Wave64 Top-K + Unique-Expert Deduplication (0 barriers!) ----
    {
        const __amdgpu_buffer_rsrc_t srd_lg = make_srd(d->rtr_lg);
        const bool sig = (d->router_flags & SigmoidRouter) != 0u;
        const bool norm = (d->router_flags & RouterNorm) != 0u;
        s_emap[tid] = 0xffu;
        if (tid == 0u) { s_meta[0] = 0u; s_meta[1] = (M * top_k > 128u) ? 1u : 0u; }
        __syncthreads();
        if (s_meta[1]) { if (tid == 0u && status) atomicOr(status, 4u); return; }

        for (uint32_t m = 0u; m < M; ++m) {
            if (tid < 64u) {
                float x0 = -INFINITY, x1 = -INFINITY, x2 = -INFINITY, x3 = -INFINITY;
                const uint32_t mb = m * experts;
                if ((tid * 4u + 3u) < experts) {
                    const float4 xv = mubuf_f32x4_glc(srd_lg, (mb + tid * 4u) << 2);
                    x0 = sig ? (1.0f / (1.0f + __expf(-xv.x))) : xv.x;
                    x1 = sig ? (1.0f / (1.0f + __expf(-xv.y))) : xv.y;
                    x2 = sig ? (1.0f / (1.0f + __expf(-xv.z))) : xv.z;
                    x3 = sig ? (1.0f / (1.0f + __expf(-xv.w))) : xv.w;
                } else {
                    const uint32_t e0 = tid * 4u;
                    if (e0 + 0u < experts) { const float z = mubuf_f32_glc(srd_lg, (mb + e0 + 0u) << 2); x0 = sig ? (1.0f / (1.0f + __expf(-z))) : z; }
                    if (e0 + 1u < experts) { const float z = mubuf_f32_glc(srd_lg, (mb + e0 + 1u) << 2); x1 = sig ? (1.0f / (1.0f + __expf(-z))) : z; }
                    if (e0 + 2u < experts) { const float z = mubuf_f32_glc(srd_lg, (mb + e0 + 2u) << 2); x2 = sig ? (1.0f / (1.0f + __expf(-z))) : z; }
                }
                float lm = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
                float mx = -INFINITY, sig_sum = 0.0f;
                uint32_t loc_bi[16];
                for (uint32_t j = 0u; j < top_k; ++j) {
                    const float best = wave64_max_dpp(lm);
                    if (j == 0u) mx = best;
                    const uint64_t m0b = __ballot(x0 == best);
                    const uint64_t m1b = __ballot(x1 == best);
                    const uint64_t m2b = __ballot(x2 == best);
                    const uint64_t m3b = __ballot(x3 == best);
                    const uint64_t ma = m0b | m1b | m2b | m3b;
                    const uint32_t wl = static_cast<uint32_t>(__ffsll(static_cast<long long>(ma)) - 1);
                    const uint32_t wq = ((m0b >> wl) & 1ULL) ? 0u
                                      : (((m1b >> wl) & 1ULL) ? 1u
                                      : (((m2b >> wl) & 1ULL) ? 2u : 3u));
                    const uint32_t bi = wl * 4u + wq;
                    if (tid == wl) {
                        if (wq == 0u) x0 = -INFINITY;
                        else if (wq == 1u) x1 = -INFINITY;
                        else if (wq == 2u) x2 = -INFINITY;
                        else x3 = -INFINITY;
                        lm = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
                    }
                    if (tid == 0u) {
                        const uint32_t mk = m * top_k + j;
                        s_wts[mk] = sig ? best : __expf(best - mx);
                        sig_sum += s_wts[mk];
                        loc_bi[j] = bi;
                    }
                }
                if (tid == 0u) {
                    const float denom = sig ? (norm ? fmaxf(sig_sum, vmm::kRouterNormClamp) : 1.0f) : sig_sum;
                    const float sc = (sig && d->router_scale != 0.0f && d->router_scale != 1.0f)
                                         ? (d->router_scale / denom)
                                         : (1.0f / denom);
                    for (uint32_t j = 0u; j < top_k; ++j) s_wts[m * top_k + j] *= sc;
                    const uint32_t dep_b = (d->router_flags >> 24) & 0xffu;
                    if (dep_b != 0u && top_k > 1u) {
                        const float thr = s_wts[m * top_k] * (static_cast<float>(dep_b) * (1.0f / 255.0f));
                        float osum = 0.0f, ksum = 0.0f;
                        for (uint32_t j = 0u; j < top_k; ++j) {
                            const uint32_t mk = m * top_k + j;
                            osum += s_wts[mk];
                            if (j > 0u && s_wts[mk] < thr) { s_wts[mk] = 0.0f; loc_bi[j] = 0xffffffffu; }
                            else ksum += s_wts[mk];
                        }
                        if (ksum > 0.0f && ksum < osum) {
                            const float ren = osum / ksum;
                            for (uint32_t j = 0u; j < top_k; ++j) s_wts[m * top_k + j] *= ren;
                        }
                    }
                    for (uint32_t j = 0u; j < top_k; ++j) {
                        const uint32_t bi = loc_bi[j];
                        if (bi >= experts) continue;
                        const uint32_t mk = m * top_k + j;
                        uint32_t found = (bi < 256u) ? static_cast<uint32_t>(s_emap[bi]) : 0xffu;
                        if (found == 0xffu) {
                            const uint32_t nu = s_meta[0];
                            if (nu < kMaxUnique) {
                                found = nu;
                                s_ueid[nu] = bi;
                                s_cnt[nu] = 0u;
                                s_meta[0] = nu + 1u;
                                if (bi < 256u) s_emap[bi] = static_cast<uint8_t>(nu);
                            } else {
                                s_meta[1] = 1u;
                            }
                        }
                        if (!s_meta[1]) {
                            const uint32_t c_raw = s_cnt[found];
                            const uint32_t c_idx = c_raw & 0xfu;
                            s_mk[found * kMaxM + c_idx] = static_cast<uint8_t>(mk);
                            s_cnt[found] = static_cast<uint8_t>((c_raw & 0xf0u) | (1u << (4u + (m >> 2))) | (c_idx + 1u));
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (s_meta[1]) { if (tid == 0u && status) atomicOr(status, 4u); return; }
    }

    // ---- Phase 3: Deduplicated Weight-Once Expert Gate+Up -> SiLU*Up -> Sub4(eq/es) ----
    // Quantize ALL M<=6 tokens of fcur directly into s_pool LDS (DELETES global efq/efs round-trip + bar_glc(1)!)
    {
        const uint32_t nu = s_meta[0];
        const uint32_t wrow_bytes = nb_d * 16u;
        auto* s_efq_b = s_pool;
        auto* s_efs   = reinterpret_cast<float*>(s_pool + 6144u);
        const bool inline_ef = (M <= 5u && nb_d <= 64u);
        const bool direct_efq = inline_ef && (M * top_k * nb_ff <= 256u);
        const uint32_t split_sh = direct_efq ? 2u : 0u;
        const uint32_t split_k = 1u << split_sh;
        const uint32_t g4_cnt = 4u >> split_sh;
        const uint32_t total_tiles = nu * nb_ff * split_k;
        auto* sm_act = reinterpret_cast<float*>(s_pool + 8704u); // 4 * 32 floats = 512 B (ends at 9216, zero overlap with s_ueid!)
        if (inline_ef) {
            const __amdgpu_buffer_rsrc_t srd_xf = make_srd(d->fcur);
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t b = hw; b < nb_d; b += 8u) {
                    const uint32_t c = b * 32u + sub;
                    const float v = (c < cols) ? mubuf_f32_glc(srd_xf, (m * cols + c) << 2) : 0.0f;
                    quant_sub4_32(b, c, cols, v, s_efq_b + m * nb_d * 16u, s_efs + m * nb_d * 2u, sub);
                }
            }
            __syncthreads();
        } else {
            const __amdgpu_buffer_rsrc_t srd_xf = make_srd(d->fcur);
            auto* efq_g = reinterpret_cast<uint8_t*>(d->efq);
            auto* efs_g = reinterpret_cast<float*>(d->efs);
            const uint32_t tot_mb = M * nb_d;
            for (uint32_t bi = wg * 8u + hw; bi < tot_mb; bi += nwg * 8u) {
                const uint32_t m = bi / nb_d, b = bi % nb_d, c = b * 32u + sub;
                const float v = (c < cols) ? mubuf_f32_glc(srd_xf, (m * cols + c) << 2) : 0.0f;
                quant_sub4_32(b, c, cols, v, efq_g + m * nb_d * 16u, efs_g + m * nb_d * 2u, sub);
            }
            tile_flag_sync(d->bar_base, wg, nwg, nwg, sense, 2u, status);
        }
        const uint4* s_efq = reinterpret_cast<const uint4*>(s_efq_b);

        for (uint32_t tile = wg; tile < total_tiles; tile += nwg) {
            const uint32_t ub = tile >> split_sh;
            const uint32_t part = tile & (split_k - 1u);
            const uint32_t g4_beg = part * g4_cnt;
            const uint32_t g4_end = g4_beg + g4_cnt;
            const uint32_t u = ub / nb_ff;
            const uint32_t blk = ub % nb_ff;
            const uint32_t eid = __builtin_amdgcn_readfirstlane(s_ueid[u]);
            const uint32_t nc = __builtin_amdgcn_readfirstlane(s_cnt[u]) & 0xfu;
            if (eid >= d->experts) continue;
            const __amdgpu_buffer_rsrc_t srd_g = make_srd(d->eg_w + static_cast<uint64_t>(eid) * d->eg_w_stride);
            const __amdgpu_buffer_rsrc_t srd_u = make_srd(d->eu_w + static_cast<uint64_t>(eid) * d->eg_w_stride);
            GPtr<const uint16_t> gs = as_gptr<const uint16_t>(d->eg_s + static_cast<uint64_t>(eid) * d->eg_s_stride);
            GPtr<const uint16_t> us = as_gptr<const uint16_t>(d->eu_s + static_cast<uint64_t>(eid) * d->eg_s_stride);

            for (uint32_t j0 = 0u; j0 < nc; j0 += 4u) {
                const uint32_t bj = (nc - j0 < 4u) ? (nc - j0) : 4u;
                const uint32_t m_idx0 = (bj > 0u) ? (static_cast<uint32_t>(s_mk[u * kMaxM + j0 + 0u]) / top_k) : 0u;
                const uint32_t m_idx1 = (bj > 1u) ? (static_cast<uint32_t>(s_mk[u * kMaxM + j0 + 1u]) / top_k) : 0u;
                const uint32_t m_idx2 = (bj > 2u) ? (static_cast<uint32_t>(s_mk[u * kMaxM + j0 + 2u]) / top_k) : 0u;
                const uint32_t m_idx3 = (bj > 3u) ? (static_cast<uint32_t>(s_mk[u * kMaxM + j0 + 3u]) / top_k) : 0u;
                for (uint32_t g4 = g4_beg; g4 < g4_end; ++g4) {
                    const uint32_t r = blk * 32u + g4 * 8u + hw;
                    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
                    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
                    if (r < d->ff_local) {
                        const uint32_t roff = r * wrow_bytes;
                        for (uint32_t b = sub; b < nb_d; b += 64u) {
                            const uint32_t b1 = b + 32u;
                            const bool has1 = (b1 < nb_d);
                            const uint4 wgv0 = mubuf_x4_nt(srd_g, roff + b * 16u);
                            const uint4 wuv0 = mubuf_x4_nt(srd_u, roff + b * 16u);
                            const uint4 wgv1 = has1 ? mubuf_x4_nt(srd_g, roff + b1 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                            const uint4 wuv1 = has1 ? mubuf_x4_nt(srd_u, roff + b1 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                            const float gsc0 = f16(gs[static_cast<uint64_t>(r) * nb_d + b]);
                            const float usc0 = f16(us[static_cast<uint64_t>(r) * nb_d + b]);
                            const float gsc1 = has1 ? f16(gs[static_cast<uint64_t>(r) * nb_d + b1]) : 0.0f;
                            const float usc1 = has1 ? f16(us[static_cast<uint64_t>(r) * nb_d + b1]) : 0.0f;
                            for (uint32_t dj = 0u; dj < bj; ++dj) {
                                const uint32_t mj = (dj == 0u) ? m_idx0 : (dj == 1u) ? m_idx1 : (dj == 2u) ? m_idx2 : m_idx3;
                                const uint32_t idx0 = mj * nb_d + b;
                                const uint4 xv0 = inline_ef ? s_efq[idx0] : mubuf_x4_glc(make_srd(d->efq), idx0 * 16u);
                                const float xs0 = inline_ef ? s_efs[idx0 * 2u] : mubuf_f32_glc(make_srd(d->efs), (idx0 * 2u) << 2);
                                int32_t dg0 = dot8(wgv0.x, xv0.x); dg0 = dot8(wgv0.y, xv0.y, dg0); dg0 = dot8(wgv0.z, xv0.z, dg0); dg0 = dot8(wgv0.w, xv0.w, dg0);
                                int32_t du0 = dot8(wuv0.x, xv0.x); du0 = dot8(wuv0.y, xv0.y, du0); du0 = dot8(wuv0.z, xv0.z, du0); du0 = dot8(wuv0.w, xv0.w, du0);
                                float pg = static_cast<float>(dg0) * (gsc0 * xs0);
                                float pu = static_cast<float>(du0) * (usc0 * xs0);
                                if (has1) {
                                    const uint32_t idx1 = mj * nb_d + b1;
                                    const uint4 xv1 = inline_ef ? s_efq[idx1] : mubuf_x4_glc(make_srd(d->efq), idx1 * 16u);
                                    const float xs1 = inline_ef ? s_efs[idx1 * 2u] : mubuf_f32_glc(make_srd(d->efs), (idx1 * 2u) << 2);
                                    int32_t dg1 = dot8(wgv1.x, xv1.x); dg1 = dot8(wgv1.y, xv1.y, dg1); dg1 = dot8(wgv1.z, xv1.z, dg1); dg1 = dot8(wgv1.w, xv1.w, dg1);
                                    int32_t du1 = dot8(wuv1.x, xv1.x); du1 = dot8(wuv1.y, xv1.y, du1); du1 = dot8(wuv1.z, xv1.z, du1); du1 = dot8(wuv1.w, xv1.w, du1);
                                    pg = fmaf(static_cast<float>(dg1), gsc1 * xs1, pg);
                                    pu = fmaf(static_cast<float>(du1), usc1 * xs1, pu);
                                }
                                if (dj == 0u) { ag0 += pg; au0 += pu; }
                                else if (dj == 1u) { ag1 += pg; au1 += pu; }
                                else if (dj == 2u) { ag2 += pg; au2 += pu; }
                                else { ag3 += pg; au3 += pu; }
                            }
                        }
                    }
                    for (uint32_t dj = 0u; dj < bj; ++dj) {
                        float ag = (dj == 0u) ? ag0 : (dj == 1u) ? ag1 : (dj == 2u) ? ag2 : ag3;
                        float au = (dj == 0u) ? au0 : (dj == 1u) ? au1 : (dj == 2u) ? au2 : au3;
                        ag = warp32_sum(ag);
                        au = warp32_sum(au);
                        if (sub == 0u) {
                            const float act = (ag / (1.0f + __expf(-ag))) * au;
                            if (direct_efq) {
                                const uint32_t mkj = s_mk[u * kMaxM + j0 + dj];
                                as_gptr<float>(d->efq)[(mkj * nb_ff + blk) * 32u + g4 * 8u + hw] = act;
                            } else {
                                sm_act[dj * 32u + (g4 - g4_beg) * 8u + hw] = act;
                            }
                        }
                    }
                }
                if (!direct_efq) {
                    __syncthreads();
                    if (hw < bj) {
                        const uint32_t mkj = s_mk[u * kMaxM + j0 + hw];
                        const uint32_t c = blk * 32u + sub;
                        uint8_t* eq_j = reinterpret_cast<uint8_t*>(d->eq) + static_cast<uint64_t>(mkj) * nb_ff * 16u;
                        float* es_j = reinterpret_cast<float*>(d->es) + static_cast<uint64_t>(mkj) * nb_ff * 2u;
                        quant_sub4_32(blk, c, d->ff_local, (c < d->ff_local) ? sm_act[hw * 32u + sub] : 0.0f, eq_j, es_j, sub);
                    }
                    __syncthreads();
                }
            }
        }
        // Quantize shared-expert activations (written to d->fo in Phase 1) into d->xq/d->xs ONCE before Phase 3's
        // barrier, eliminating the Phase 4 fo alias, 240x redundant quantization, and tile_flag_sync(..., 4u)!
        uint32_t sh_q_wgs = 0u;
        if (d->sh_ff > 0u) {
            const uint32_t tot_sb = M * nb_sh;
            sh_q_wgs = (tot_sb + 7u) >> 3;
            if (wg < sh_q_wgs) {
                const __amdgpu_buffer_rsrc_t srd_sht = make_srd(d->fo);
                auto* xq_g = reinterpret_cast<int8_t*>(d->xq);
                auto* xs_g = reinterpret_cast<float*>(d->xs);
                const uint32_t bi = wg * 8u + hw;
                if (bi < tot_sb) {
                    const uint32_t m = bi / nb_sh, b = bi % nb_sh, c = b * 32u + sub;
                    const float v = (c < d->sh_ff) ? mubuf_f32_glc(srd_sht, (m * d->sh_ff + c) << 2) : 0.0f;
                    quant_q8_32(b, c, d->sh_ff, v, xq_g + m * d->sh_ff, xs_g + m * nb_sh, sub);
                }
            }
        }
        const uint32_t p3_prod = (total_tiles > sh_q_wgs) ? total_tiles : sh_q_wgs;
        tile_flag_sync(d->bar_base, wg, (p3_prod < nwg) ? p3_prod : nwg, nwg, sense, 3u, status);
        // Atomic-free 10-12 WG quantization of d->efq -> d->eq/d->es (1 iteration/WG, 12-WG barrier, 0 atomics, 0 __threadfence!)
        if (direct_efq) {
            const uint32_t tot_eb_all = M * top_k * nb_ff;
            const uint32_t q_wgs = (tot_eb_all + 7u) >> 3;
            if (wg < q_wgs) {
                const __amdgpu_buffer_rsrc_t srd_efq = make_srd(d->efq);
                auto* eq_g = reinterpret_cast<uint8_t*>(d->eq);
                auto* es_g = reinterpret_cast<float*>(d->es);
                const uint32_t eb = wg * 8u + hw;
                if (eb < tot_eb_all) {
                    const bool aligned_ff = ((d->ff_local & 31u) == 0u);
                    const uint32_t c = aligned_ff ? sub : ((eb % nb_ff) * 32u + sub);
                    const uint32_t lim_c = aligned_ff ? 32u : d->ff_local;
                    const float v = (c < lim_c) ? mubuf_f32_glc(srd_efq, (eb * 32u + sub) << 2) : 0.0f;
                    quant_sub4_32(eb, c, lim_c, v, eq_g, es_g, sub);
                }
            }
            tile_flag_sync(d->bar_base, wg, q_wgs, nwg, sense, 4u, status);
        }
    }

    // ---- Phase 4: LDS-Cached + Register-Accumulated 2x-Prefetch Expert Down + Shared Down -> fo[M, d] ----
    // Handles ALL M=1..12 in bm<=4 chunks with ZERO global eq/es/xq/xs loads inside the row loop and ZERO s_acc RMW!
    {
        const uint32_t sub8 = lane & 7u, r_in_w = lane >> 3;
        const uint32_t bm_max_p4 = (d->top_k * nb_ff <= 64u && d->sh_ff <= 256u) ? 4u
                                 : ((d->top_k * nb_ff <= 128u && d->sh_ff <= 512u) ? 2u : 1u);
        // s_pool layout (<= 6800 B, zero overlap with s_ueid at 9216!):
        auto* s_wred = reinterpret_cast<float*>(s_pool + 6288u);

        for (uint32_t m0 = 0u; m0 < M; m0 += bm_max_p4) {
            const uint32_t bm = (M - m0 < bm_max_p4) ? (M - m0) : bm_max_p4;
            {
                const uint32_t mk0_l = m0 * d->top_k;
                auto* s_eq = reinterpret_cast<uint4*>(s_pool);
                auto* s_es = reinterpret_cast<float*>(s_pool + 4096u);
                const __amdgpu_buffer_rsrc_t srd_eq = make_srd(d->eq);
                const __amdgpu_buffer_rsrc_t srd_es = make_srd(d->es);
                const uint32_t tot_eb = bm * d->top_k * nb_ff;
                for (uint32_t eb = tid; eb < tot_eb; eb += kThreads) {
                    const uint32_t geb = mk0_l * nb_ff + eb;
                    s_eq[eb] = mubuf_x4_glc(srd_eq, geb << 4);
                    s_es[eb] = mubuf_f32_glc(srd_es, (geb * 2u) << 2);
                }
            }
            if (d->sh_ff > 0u) {
                auto* s_xq_b = reinterpret_cast<int8_t*>(s_pool + 5120u);
                auto* s_xs = reinterpret_cast<float*>(s_pool + 6144u);
                auto* s_shw = reinterpret_cast<float*>(s_pool + 6272u);
                const __amdgpu_buffer_rsrc_t srd_xq = make_srd(d->xq);
                const __amdgpu_buffer_rsrc_t srd_xs = make_srd(d->xs);
                const uint32_t n16_sh = d->sh_ff >> 4;
                auto* s_xq_u4 = reinterpret_cast<uint4*>(s_xq_b);
                for (uint32_t i = tid; i < bm * n16_sh; i += kThreads) {
                    s_xq_u4[i] = mubuf_x4_glc(srd_xq, m0 * d->sh_ff + (i << 4));
                }
                for (uint32_t i = tid; i < bm * nb_sh; i += kThreads) {
                    s_xs[i] = mubuf_f32_glc(srd_xs, (m0 * nb_sh + i) << 2);
                }
                if (tid < bm) s_shw[tid] = d->shg_w ? mubuf_f32_glc(make_srd(d->sh_wt), (m0 + tid) << 2) : 1.0f;
            }
            __syncthreads();
#if VJ_DENSE_W4
            if (d->sh_ff > 0u) perm_sum_lds_w4(reinterpret_cast<uint4*>(s_pool + 5120u), s_xsum_p, bm * nb_sh);
#endif
            for (uint32_t r_base = wg * 8u; r_base < d->d; r_base += nwg * 8u) {
                const uint32_t r = r_base + r_in_w;
                float wa0 = 0.0f, wa1 = 0.0f, wa2 = 0.0f, wa3 = 0.0f;
                if (r < d->d) {
                    const uint32_t roff = r * (nb_ff << 4);
                    const uint32_t nu_r = s_meta[0];
                    const uint32_t mk0_r = m0 * d->top_k;
                    const uint32_t cmask = 1u << (4u + (m0 >> 2));
                    const uint4* s_eq_r = reinterpret_cast<const uint4*>(s_pool);
                    const float* s_es_r = reinterpret_cast<const float*>(s_pool + 4096u);
                    for (uint32_t u = wave; u < nu_r; u += 4u) {
                        const uint32_t eid0 = __builtin_amdgcn_readfirstlane(s_ueid[u]);
                        const uint32_t craw = __builtin_amdgcn_readfirstlane(s_cnt[u]);
                        const uint32_t nc0  = craw & 0xfu;
                        if (eid0 < d->experts && (bm_max_p4 != 4u || (craw & cmask))) {
                            const __amdgpu_buffer_rsrc_t srd_ed = make_srd(d->ed_w + static_cast<uint64_t>(eid0) * d->ed_w_stride);
                            GPtr<const uint16_t> eds = as_gptr<const uint16_t>(d->ed_s + static_cast<uint64_t>(eid0) * d->ed_s_stride) + static_cast<uint64_t>(r) * nb_ff;
                            for (uint32_t b_blk = sub8; b_blk < nb_ff; b_blk += 8u) {
                                const uint4 wv0 = mubuf_x4_nt(srd_ed, roff + b_blk * 16u);
                                const float edsc0 = f16(eds[b_blk]);
                                for (uint32_t c = 0u; c < nc0; ++c) {
                                    const uint32_t mk = s_mk[u * kMaxM + c];
                                    const uint32_t dm = (mk / d->top_k) - m0;
                                    if (dm >= bm) continue;
                                    const uint32_t leb = (mk - mk0_r) * nb_ff + b_blk;
                                    const uint4 xv = s_eq_r[leb];
                                    int32_t dp = dot8(wv0.x, xv.x); dp = dot8(wv0.y, xv.y, dp); dp = dot8(wv0.z, xv.z, dp); dp = dot8(wv0.w, xv.w, dp);
                                    float aj = static_cast<float>(dp) * (edsc0 * s_es_r[leb]);
                                    aj += __shfl_xor(aj, 4, 8); aj += __shfl_xor(aj, 2, 8); aj += __shfl_xor(aj, 1, 8);
                                    const float term = s_wts[mk] * aj;
                                    if (dm == 0u) wa0 += term; else if (dm == 1u) wa1 += term; else if (dm == 2u) wa2 += term; else wa3 += term;
                                }
                            }
                        }
                    }
                    if (d->sh_ff > 0u && wave == 0u) {
                        const uint4* s_xq_r = reinterpret_cast<const uint4*>(s_pool + 5120u);
                        const float* s_xs_r = reinterpret_cast<const float*>(s_pool + 6144u);
                        const float* s_shw_r = reinterpret_cast<const float*>(s_pool + 6272u);
                        const __amdgpu_buffer_rsrc_t srd_sd = make_srd(d->sd_w);
                        GPtr<const uint16_t> sds = as_gptr<const uint16_t>(d->sd_s);
                        const uint32_t n16_sh = d->sh_ff >> 4;
                        float ash0 = 0.0f, ash1 = 0.0f, ash2 = 0.0f, ash3 = 0.0f;
#if VJ_DENSE_W4
                        for (uint32_t b = sub8; b < nb_sh; b += 8u) {
                            const uint4 uw = xor8_w4(mubuf_x4_nt(srd_sd, r * (d->sh_ff >> 1) + (b << 4)));
                            const float sdsc = f16(sds[static_cast<uint64_t>(r) * nb_sh + b]);
                            for (uint32_t dm = 0u; dm < bm; ++dm) {
                                const uint32_t bi = dm * nb_sh + b;
                                int32_t dp = -s_xsum_p[bi];
                                #pragma nounroll
                                for (uint32_t k = 0u; k < 2u; ++k) {
                                    const uint4 xv = s_xq_r[bi * 2u + k];
                                    const uint32_t ua = k ? uw.z : uw.x, ub = k ? uw.w : uw.y;
                                    dp = dot4(ua & 0x0F0F0F0Fu, xv.x, dp);
                                    dp = dot4((ua >> 4) & 0x0F0F0F0Fu, xv.y, dp);
                                    dp = dot4(ub & 0x0F0F0F0Fu, xv.z, dp);
                                    dp = dot4((ub >> 4) & 0x0F0F0F0Fu, xv.w, dp);
                                }
                                const float p = static_cast<float>(dp) * (sdsc * s_xs_r[bi]);
                                if (dm == 0u) ash0 += p; else if (dm == 1u) ash1 += p; else if (dm == 2u) ash2 += p; else ash3 += p;
                            }
                        }
#else
                        for (uint32_t t = sub8; t < n16_sh; t += 8u) {
                            const uint4 wv = mubuf_x4_nt(srd_sd, r * d->sh_ff + (t << 4));
                            const uint32_t b = t >> 1;
                            const float sdsc = f16(sds[static_cast<uint64_t>(r) * nb_sh + b]);
                            for (uint32_t dm = 0u; dm < bm; ++dm) {
                                const uint4 xv = s_xq_r[dm * n16_sh + t];
                                int32_t dp = dot4(wv.x, xv.x); dp = dot4(wv.y, xv.y, dp); dp = dot4(wv.z, xv.z, dp); dp = dot4(wv.w, xv.w, dp);
                                const float p = static_cast<float>(dp) * (sdsc * s_xs_r[dm * nb_sh + b]);
                                if (dm == 0u) ash0 += p; else if (dm == 1u) ash1 += p; else if (dm == 2u) ash2 += p; else ash3 += p;
                            }
                        }
#endif
                        for (uint32_t dm = 0u; dm < bm; ++dm) {
                            float ash = (dm == 0u) ? ash0 : (dm == 1u) ? ash1 : (dm == 2u) ? ash2 : ash3;
                            ash += __shfl_xor(ash, 4, 8); ash += __shfl_xor(ash, 2, 8); ash += __shfl_xor(ash, 1, 8);
                            const float term = s_shw_r[dm] * ash;
                            if (dm == 0u) wa0 += term; else if (dm == 1u) wa1 += term; else if (dm == 2u) wa2 += term; else wa3 += term;
                        }
                    }
                }
                if (sub8 == 0u) {
                    const uint32_t b_w = (wave * 8u + r_in_w) * 4u;
                    s_wred[b_w + 0u] = wa0; s_wred[b_w + 1u] = wa1;
                    s_wred[b_w + 2u] = wa2; s_wred[b_w + 3u] = wa3;
                }
                __syncthreads();
                if (tid < 8u * bm) {
                    const uint32_t ri = tid / bm, dm = tid % bm;
                    if (r_base + ri < d->d) {
                        as_gptr<float>(d->fo)[(m0 + dm) * d->d + r_base + ri] =
                            s_wred[(0u * 8u + ri) * 4u + dm] + s_wred[(1u * 8u + ri) * 4u + dm] +
                            s_wred[(2u * 8u + ri) * 4u + dm] + s_wred[(3u * 8u + ri) * 4u + dm];
                    }
                }
                __syncthreads();
            }
        }
    }
    tile_flag_sync(d->bar_base, wg, nwg, nwg, sense, 5u, status);

    // ---- Phase 5: Fused M-Token BAR0 AllReduce + 240-WG HcPost (+ deterministic 8-seg SS for next launch!) ----
    const uint32_t li_s = d->pad0 ? d->pad0 : d->hc;
    const uint32_t ss_mode = (write_next_ss && d->d == 2048u && M * d->hc <= 48u) ? 2u : 0u;
    bool need_hc = (d->ar_desc == 0ull);
    if (!need_hc) {
        const uint32_t rc = ar_tile_hcpost_ss_verify_m(d->ar_desc, d->hc_buf, d->li_ffn, d->bar_base,
                (li_s << 8) | d->hc, (d->d << 8) | M,
                6u | (ss_mode << 6), sense, status);
        if (rc == 0u) return;
        need_hc = (rc == 2u);
    }
    if (need_hc && d->hc > 0u) {
        const uint64_t next_ss_va = ss_mode ? (d->bar_base + (22ull + 10ull) * 128ull) : 0ull;
        hc_post_ss_verify_m(d->hc_buf, d->fo, d->li_ffn, next_ss_va, (li_s << 8) | d->hc, (d->d << 8) | M, wg, nwg);
    }
    VJ_VPROF_BAR_U64(&d->bar_base, 12u, static_cast<uint64_t>(s_meta[0]), wg, tid);
    VJ_VPROF_BAR(&d->bar_base, 15u, wg, tid);
}

// ============================================================================
// Shared M-Token HC Pre-Mix helper (glc=1 coherent, weight-once across M<=12!)
//   Stage A: HcNorm + Q8  (uses bar0)
//   Stage B: hc_down GEMV (uses bar0 + 1)
//   Stage C: HcActScale(LDS) + hc_up + HcReduce + Q8 (+ optional F32) (uses bar0 + 2)
// ============================================================================
namespace {

// Zero-spill noinline direct weight-once M-token Q8 GEMV (used by hc_down where cols=8192; 0 B LDS, 0 B private!)
__device__ __attribute__((noinline)) void gemv_q8_verify_m(
    uint64_t w_va, uint64_t wd_va, uint64_t x_va, uint64_t xd_va, uint64_t y_va,
    uint32_t rows, uint32_t cols, uint32_t M, uint32_t wg, uint32_t nwg);

// 5-arg LDS-cached concurrent multi-matrix weight-once M-token Q8 GEMV (cols <= 4096)
// mode: 1 = Gdn(qkvz||ba), 2 = Gdn(ssm_out), 3 = Gqa(Q||K||V), 4 = Gqa(O)
#if VJ_DENSE_W4
struct alignas(16) LdsGemvW4 { uint4 xq[512]; float xd[256]; int32_t xsum[256]; };
#else
struct alignas(16) LdsGemvW4 { uint4 xq[512]; float xd[256]; };
#endif

template <uint32_t Mode>
__device__ __forceinline__ void gemv_q8_verify_lds(
    uint64_t desc_va, uint32_t M, uint32_t wg, uint32_t nwg, LdsGemvW4& s_g,
    uint32_t gdn_cfg = 0u, const uint32_t* __restrict__ status = nullptr);

__device__ __attribute__((noinline)) void hc_post_ss_verify_m(
    uint64_t hc_buf_va, uint64_t mo_va, uint64_t inj_va, uint64_t ss_va,
    uint32_t hc_li, uint32_t cols_M, uint32_t wg, uint32_t nwg);

// Fused Single-flag FP16-wire BAR0 P2P AllReduce + 4-Wave Parallel HcPost + 8-seg SS for M=1..12 verify!
// Pure leaf noinline (0 nested calls, 0 B stack!). Returns 0=error, 1=fused_hc done, 2=non-fused AR done.
// phase_flags: bits 0..3 = phase, bit 4 (0x10) = do_final_sync, bits 6..7 = ss_mode (0=none, 1=+10*128, 2=+32*128).
__device__ __attribute__((noinline)) uint32_t ar_tile_hcpost_ss_verify_m(
    uint64_t ar_desc_va, uint64_t hc_buf_va, uint64_t inj_va, uint64_t bar_base,
    uint32_t hc_li, uint32_t cols_M, uint32_t phase_flags, uint32_t sense,
    uint32_t* status) {
    const uint32_t tid = fresh_tid(), wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    const uint32_t phase = phase_flags & 0xFu;
    const bool do_final_sync = (phase_flags & 0x10u) != 0u;
    const uint32_t ss_mode = (phase_flags >> 6) & 3u;
    const uint64_t ss_va = (ss_mode == 1u) ? (bar_base + 10ull * 128ull)
                         : ((ss_mode == 2u) ? (bar_base + 32ull * 128ull) : 0ull);
    const uint32_t hc = hc_li & 0xffu, li_stride = hc_li >> 8;
    const uint32_t M = cols_M & 0xffu, cols = cols_M >> 8;
    __shared__ vegajet::vmar::ArTileDesc d;
    __shared__ float s_pw[4];
    __shared__ uint32_t s_ok;
    if (tid < sizeof(vegajet::vmar::ArTileDesc) / 4u) {
        reinterpret_cast<uint32_t*>(&d)[tid] = as_gptr<const uint32_t>(ar_desc_va)[tid];
    }
    __syncthreads();
    const uint32_t tiles = vegajet::vmar::ar_tiles(d);
    const uint32_t row_stride = vegajet::vmar::ar_row_stride(d);
    const bool fast_fp16 = ((d.reserved[0] & vegajet::vmar::kArFlagFp16Wire) != 0u) &&
                           (d.n > 1u) && (d.n <= 4u) && (tiles <= nwg) &&
                           ((d.rows & 7u) == 0u) && ((d.tile_rows & 7u) == 0u) && ((row_stride & 7u) == 0u);
    const bool fused_hc = fast_fp16 && (hc > 0u) && (hc <= 4u) && (cols == 2048u) &&
                          (d.tile_rows == 256u) && (d.rows == M * cols);
    if (fast_fp16) {
        typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
        const uint32_t pairs_row = row_stride >> 1;
        const uint64_t bank_p = static_cast<uint64_t>(d.epoch & 1u) * d.n * pairs_row;
        const __amdgpu_buffer_rsrc_t srd_part = make_srd(d.partial);
        GPtr<uint32_t> arr_p = as_gptr<uint32_t>(bar_base + 32ull);
        if (wg < tiles) {
            const uint32_t t = wg;
            const uint32_t r0 = t * d.tile_rows;
            const uint32_t r1 = (r0 + d.tile_rows < d.rows) ? (r0 + d.tile_rows) : d.rows;
            const uint32_t nq = (r1 - r0) >> 3;
            for (uint32_t q = tid; q < nq; q += kThreads) {
                const uint32_t r = r0 + (q << 3);
                const float4 p0 = mubuf_f32x4_glc(srd_part, r << 2);
                const float4 p1 = mubuf_f32x4_glc(srd_part, (r + 4u) << 2);
                const __half2 h0 = __float22half2_rn(make_float2(p0.x, p0.y));
                const __half2 h1 = __float22half2_rn(make_float2(p0.z, p0.w));
                const __half2 h2 = __float22half2_rn(make_float2(p1.x, p1.y));
                const __half2 h3 = __float22half2_rn(make_float2(p1.z, p1.w));
                const u32x4 pv = {
                    *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3)
                };
                const uint32_t q_off = (r0 >> 3) + q;
                for (uint32_t c = 0u; c < d.n; ++c) {
                    if (c == d.me) continue;
                    GPtr<uint32_t> dst_base = as_gptr<uint32_t>(d.peer_rx[c]) + bank_p + static_cast<uint64_t>(d.me) * pairs_row;
                    __builtin_nontemporal_store(pv, reinterpret_cast<GPtr<u32x4>>(dst_base) + q_off);
                }
            }
            if (fused_hc && hc > 1u && inj_va && tid < hc) {
                const uint32_t m_t = t >> 3;
                const __amdgpu_buffer_rsrc_t srd_inj = make_srd(inj_va);
                float inj_v[4];
                for (uint32_t c = 0u; c < hc; ++c) inj_v[c] = mubuf_f32_glc(srd_inj, (m_t * li_stride + c) << 2);
                s_pw[tid] = vmm::hc_post_weight_gated(inj_v, hc, tid);
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __threadfence_system();
            __syncthreads();
            if (tid == 0u) {
                const uint32_t arr = __atomic_fetch_add(arr_p, 1u, __ATOMIC_RELAXED) + 1u;
                if (arr == tiles) {
                    __atomic_store_n(arr_p, 0u, __ATOMIC_RELAXED);
                    __threadfence_system();
                    const uint64_t foff = static_cast<uint64_t>(d.me) * vegajet::vmar::kPeerFlagU32Stride;
                    for (uint32_t c = 0u; c < d.n; ++c) {
                        if (c == d.me) continue;
                        __atomic_store_n(as_gptr<uint32_t>(d.peer_flag[c]) + foff, d.epoch, __ATOMIC_RELEASE);
                    }
                }
                constexpr uint64_t kTimeoutTicks = 200000000ULL;
                const uint64_t t0 = vegajet::vmar::ar_clock();
                uint32_t ok = 1u;
                for (uint32_t c = 0u; c < d.n && ok; ++c) {
                    if (c == d.me) continue;
                    GPtr<const uint32_t> fp = as_gptr<const uint32_t>(d.flag) + static_cast<uint64_t>(c) * vegajet::vmar::kPeerFlagU32Stride;
                    while (static_cast<int32_t>(ld_u32_glc(fp) - d.epoch) < 0) {
                        if ((vegajet::vmar::ar_clock() - t0) >= kTimeoutTicks) { ok = 0u; break; }
                        __builtin_amdgcn_s_sleep(1);
                    }
                }
                s_ok = ok;
#ifdef VJ_VERIFY_SUBPROF
                if (wg == 0u) {
                    const uint32_t wslot = (phase == 8u) ? 5u : ((phase == 10u) ? 6u : 7u);
                    as_gptr<uint64_t>(bar_base + 128ull)[wslot] = vegajet::vmar::ar_clock() - t0;
                }
#endif
            }
            __syncthreads();
            if (!s_ok) { if (tid == 0u && status) atomicOr(status, 2u); return 0u; }
            const uint32_t n4 = (r1 - r0) >> 2;
            GPtr<const uint2> rx2 = reinterpret_cast<GPtr<const uint2>>(as_gptr<const uint32_t>(d.rx) + bank_p);
            const uint64_t p2_stride = pairs_row >> 1;
            if (fused_hc) {
                // 4-Wave Parallel AR Reduce + HcPost + 8-seg SS (all 4 HC streams simultaneously, 0 B s_mv LDS!)
                if (wave < hc) {
                    const uint32_t m_t = t >> 3, seg = t & 7u;
                    const uint32_t r = r0 + (lane << 2);
                    const uint32_t p2 = r >> 2;
                    const float4 lp_raw = mubuf_f32x4_glc(srd_part, r << 2);
                    const float2 l01 = __half22float2(__float22half2_rn(make_float2(lp_raw.x, lp_raw.y)));
                    const float2 l23 = __half22float2(__float22half2_rn(make_float2(lp_raw.z, lp_raw.w)));
                    float4 mv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (d.n == 3u) {
                        const uint32_t rA = (d.me == 0u) ? 1u : 0u;
                        const uint32_t rB = (d.me == 2u) ? 1u : 2u;
                        uint2 wA, wB;
                        asm volatile(
                            "global_load_dwordx2 %0, %2, off glc slc\n\t"
                            "global_load_dwordx2 %1, %3, off glc slc\n\t"
                            "s_waitcnt vmcnt(0)\n"
                            : "=&v"(wA), "=&v"(wB)
                            : "v"(rx2 + static_cast<uint64_t>(rA) * p2_stride + p2),
                              "v"(rx2 + static_cast<uint64_t>(rB) * p2_stride + p2)
                            : "memory");
                        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&wA.x));
                        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&wA.y));
                        const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&wB.x));
                        const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&wB.y));
                        const float2 c0_01 = (d.me == 0u) ? l01 : a01;
                        const float2 c0_23 = (d.me == 0u) ? l23 : a23;
                        const float2 c1_01 = (d.me == 1u) ? l01 : ((d.me == 0u) ? a01 : b01);
                        const float2 c1_23 = (d.me == 1u) ? l23 : ((d.me == 0u) ? a23 : b23);
                        const float2 c2_01 = (d.me == 2u) ? l01 : b01;
                        const float2 c2_23 = (d.me == 2u) ? l23 : b23;
                        mv.x = (c0_01.x + c1_01.x) + c2_01.x;
                        mv.y = (c0_01.y + c1_01.y) + c2_01.y;
                        mv.z = (c0_23.x + c1_23.x) + c2_23.x;
                        mv.w = (c0_23.y + c1_23.y) + c2_23.y;
                    } else {
                        for (uint32_t c = 0u; c < d.n; ++c) {
                            float2 f01, f23;
                            if (c == d.me) { f01 = l01; f23 = l23; }
                            else {
                                uint2 wc;
                                asm volatile("global_load_dwordx2 %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)\n"
                                             : "=&v"(wc) : "v"(rx2 + static_cast<uint64_t>(c) * p2_stride + p2) : "memory");
                                f01 = __half22float2(*reinterpret_cast<const __half2*>(&wc.x));
                                f23 = __half22float2(*reinterpret_cast<const __half2*>(&wc.y));
                            }
                            mv.x += f01.x; mv.y += f01.y; mv.z += f23.x; mv.w += f23.y;
                        }
                    }
                    const float w = (hc > 1u && inj_va) ? s_pw[wave] : 1.0f;
                    const uint32_t row = m_t * hc + wave;
                    const uint32_t hi4 = row * 512u + seg * 64u + lane;
                    GPtr<float4> hc4 = as_gptr<float4>(hc_buf_va);
                    float4 h = hc4[hi4];
                    h.x = fmaf(mv.x, w, h.x);
                    h.y = fmaf(mv.y, w, h.y);
                    h.z = fmaf(mv.z, w, h.z);
                    h.w = fmaf(mv.w, w, h.w);
                    hc4[hi4] = h;
                    if (ss_va) {
                        const float ws = wave_sum(fmaf(h.x, h.x, fmaf(h.y, h.y, fmaf(h.z, h.z, h.w * h.w))));
                        if (lane == 0u) as_gptr<float>(ss_va)[row * 8u + seg] = ws;
                    }
                }
            } else {
                GPtr<float4> out4 = as_gptr<float4>(d.out);
                for (uint32_t q4 = tid; q4 < n4; q4 += kThreads) {
                    const uint32_t r = r0 + (q4 << 2);
                    const uint32_t p2 = r >> 2;
                    const float4 lp_raw = mubuf_f32x4_glc(srd_part, r << 2);
                    const float2 l01 = __half22float2(__float22half2_rn(make_float2(lp_raw.x, lp_raw.y)));
                    const float2 l23 = __half22float2(__float22half2_rn(make_float2(lp_raw.z, lp_raw.w)));
                    float4 mv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (uint32_t c = 0u; c < d.n; ++c) {
                        float2 f01, f23;
                        if (c == d.me) { f01 = l01; f23 = l23; }
                        else {
                            uint2 wc;
                            asm volatile("global_load_dwordx2 %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)\n"
                                         : "=&v"(wc) : "v"(rx2 + static_cast<uint64_t>(c) * p2_stride + p2) : "memory");
                            f01 = __half22float2(*reinterpret_cast<const __half2*>(&wc.x));
                            f23 = __half22float2(*reinterpret_cast<const __half2*>(&wc.y));
                        }
                        mv.x += f01.x; mv.y += f01.y; mv.z += f23.x; mv.w += f23.y;
                    }
                    out4[r >> 2] = mv;
                }
            }
        }
    } else {
        asm volatile("buffer_wbinvl1" ::: "memory");
        for (uint32_t t = wg; t < tiles; t += nwg) {
            vegajet::vmar::ar_push_tile(d, t, tid, kThreads);
            __syncthreads();
            if (tid == 0u) vegajet::vmar::ar_post_flags(d, t);
        }
        for (uint32_t t = wg; t < tiles; t += nwg) {
            if (tid == 0u) s_ok = vegajet::vmar::ar_wait_tile(d, t, status) ? 1u : 0u;
            __syncthreads();
            if (!s_ok) { if (tid == 0u && status) atomicOr(status, 2u); return 0u; }
            vegajet::vmar::ar_reduce_tile(d, t, tid, kThreads);
            __syncthreads();
        }
    }
    if (do_final_sync || !fused_hc) {
        const uint32_t tag = (sense << 4) | (phase & 0xFu);
        const uint32_t lim = (tiles < nwg) ? tiles : nwg;
        if (wg < lim) {
            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            __syncthreads();
            if (tid == 0u) st_u32_glc(as_gptr<uint32_t>(bar_base) + 64u + wg, tag);
        }
        if (tid < lim) {
            GPtr<const uint32_t> fp = as_gptr<const uint32_t>(bar_base) + 64u + tid;
            uint32_t spin = 0u;
            #pragma nounroll
            while (spin < 5000000u && static_cast<int32_t>(ld_u32_glc(fp) - tag) < 0) {
                __builtin_amdgcn_s_sleep(1);
                ++spin;
            }
            if (spin == 5000000u && status) atomicOr(status, 2u);
        }
        __syncthreads();
    }
#ifdef VJ_VERIFY_SUBPROF
    if (__builtin_expect(((wg) | (tid)) == 0u, 0))
        as_gptr<uint64_t>(bar_base + 128ull)[phase & 15u] = __builtin_amdgcn_s_memrealtime();
#endif
    return fused_hc ? 1u : 2u;
}

__device__ __attribute__((noinline)) void hc_post_verify_m(
    uint64_t hc_buf_va, uint64_t mo_va, uint64_t inj_va,
    uint32_t hc, uint32_t cols, uint32_t li_stride,
    uint32_t M, uint32_t wg, uint32_t nwg) {
    const uint32_t tid = fresh_tid();
    const __amdgpu_buffer_rsrc_t srd_mo = make_srd(mo_va);
    const __amdgpu_buffer_rsrc_t srd_inj = make_srd(inj_va);
    GPtr<float> hc_buf = as_gptr<float>(hc_buf_va);
    const uint32_t tot = M * hc * cols;
    for (uint32_t i = wg * kThreads + tid; i < tot; i += nwg * kThreads) {
        const uint32_t m = i / (hc * cols), rem = i % (hc * cols), ch = rem / cols, col = rem % cols;
        float w = 1.0f;
        if (hc > 1u && inj_va != 0ull) {
            float inj_v[4];
            for (uint32_t c = 0u; c < hc; ++c) inj_v[c] = mubuf_f32_glc(srd_inj, (m * li_stride + c) << 2);
            w = vmm::hc_post_weight_gated(inj_v, hc, ch);
        }
        hc_buf[i] = fmaf(mubuf_f32_glc(srd_mo, (m * cols + col) << 2), w, hc_buf[i]);
    }
}

__device__ __attribute__((noinline)) void hc_post_ss_verify_m(
    uint64_t hc_buf_va, uint64_t mo_va, uint64_t inj_va, uint64_t ss_va,
    uint32_t hc_li, uint32_t cols_M, uint32_t wg, uint32_t nwg) {
    const uint32_t tid = fresh_tid();
    const uint32_t hc = hc_li & 0xffu, li_stride = hc_li >> 8;
    const uint32_t M = cols_M & 0xffu, cols = cols_M >> 8;
    const __amdgpu_buffer_rsrc_t srd_mo = make_srd(mo_va);
    const __amdgpu_buffer_rsrc_t srd_inj = make_srd(inj_va);
    GPtr<float> hc_buf = as_gptr<float>(hc_buf_va);
    if (ss_va != 0ull && M * hc <= 48u && cols == 2048u) {
        __shared__ float s_ss[4];
        const uint32_t lane = tid & 63u, wave = tid >> 6;
        const uint32_t tot_tiles = M * hc * 8u;
        GPtr<float> ss_p = as_gptr<float>(ss_va);
        for (uint32_t tile = wg; tile < tot_tiles; tile += nwg) {
            const uint32_t row = tile >> 3, seg = tile & 7u;
            const uint32_t m = row / hc, ch = row % hc, col = seg * 256u + tid;
            float w = 1.0f;
            if (hc > 1u && inj_va != 0ull) {
                float inj_v[4];
                for (uint32_t c = 0u; c < hc; ++c) inj_v[c] = mubuf_f32_glc(srd_inj, (m * li_stride + c) << 2);
                w = vmm::hc_post_weight_gated(inj_v, hc, ch);
            }
            const uint32_t hi = row * 2048u + col;
            const float nx = fmaf(mubuf_f32_glc(srd_mo, (m * 2048u + col) << 2), w, hc_buf[hi]);
            hc_buf[hi] = nx;
            const float ws = wave_sum(nx * nx);
            if (lane == 0u) s_ss[wave] = ws;
            __syncthreads();
            // Bit-exact deterministic per-segment partial sum (ZERO atomicAdd non-determinism!)
            if (tid == 0u) ss_p[row * 8u + seg] = s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3];
            __syncthreads();
        }
        return;
    }
    const uint32_t tot = M * hc * cols;
    for (uint32_t i = wg * kThreads + tid; i < tot; i += nwg * kThreads) {
        const uint32_t m = i / (hc * cols), rem = i % (hc * cols), ch = rem / cols, col = rem % cols;
        float w = 1.0f;
        if (hc > 1u && inj_va != 0ull) {
            float inj_v[4];
            for (uint32_t c = 0u; c < hc; ++c) inj_v[c] = mubuf_f32_glc(srd_inj, (m * li_stride + c) << 2);
            w = vmm::hc_post_weight_gated(inj_v, hc, ch);
        }
        hc_buf[i] = fmaf(mubuf_f32_glc(srd_mo, (m * cols + col) << 2), w, hc_buf[i]);
    }
}

template <bool F32Only = true>
__device__ __forceinline__ bool hc_pre_verify(
    const HcSiteDesc& hc, uint64_t hc_buf_va, float eps,
    uint64_t out_f32_va, uint64_t out_q8_va, uint64_t out_sc_va,
    uint64_t bar_base, uint32_t phase0,
    uint32_t M, uint32_t sense, uint32_t wg, uint32_t nwg, uint32_t /*tid_in*/,
    uint32_t* status, bool do_final_bar, bool has_inject = true,
    uint64_t precomp_ss_va = 0ull) {
    const uint32_t tid = fresh_tid();

    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    const uint32_t d = hc.d, nb_d = d >> 5, n16_d = d >> 4;
    const uint32_t hc_n = hc.hc, K = hc.hc_rank, nb_k = K >> 5, n16_k = K >> 4;
    const uint32_t dn_rows = has_inject ? (K + hc_n) : K;

    // Stage A: HcNorm + Q8 over M * hc_n rows (240-WG 100%-GPU path when precomp_ss_va != 0!)
    {
        const __amdgpu_buffer_rsrc_t srd_in = make_srd(hc_buf_va);
        GPtr<const float> nw = as_gptr<const float>(hc.norm_w);
        GPtr<float> xn = as_gptr<float>(hc.xn);
        auto* xq = reinterpret_cast<int8_t*>(hc.xq);
        auto* xd = reinterpret_cast<float*>(hc.xd);
        const uint32_t tot = M * hc_n;
        if (precomp_ss_va != 0ull && tot <= 48u && d == 2048u) {
            const __amdgpu_buffer_rsrc_t srd_ss = make_srd(precomp_ss_va);
            const uint32_t tot_blk = tot << 6;
            for (uint32_t bi = wg * 8u + hw; bi < tot_blk; bi += nwg * 8u) {
                const uint32_t idx = bi >> 6, blk = bi & 63u, r = idx % hc_n, c = (blk << 5) + sub;
                // Fixed-order deterministic sum of the 8 segment partial sums via 2x float4 loads (4x fewer L2 ops, 100% bit-exact!)
                const uint32_t sb8 = idx << 3;
                const float4 s03 = mubuf_f32x4_glc(srd_ss, sb8 << 2);
                const float4 s47 = mubuf_f32x4_glc(srd_ss, (sb8 + 4u) << 2);
                const float ss = ((s03.x + s03.y) + (s03.z + s03.w)) + ((s47.x + s47.y) + (s47.z + s47.w));
                const float inv = rsqrtf(ss * (1.0f / 2048.0f) + eps);
                const float v = mubuf_f32_glc(srd_in, ((idx << 11) + c) << 2) * inv * (nw ? nw[(r << 11) + c] : 1.0f);
                xn[(idx << 11) + c] = v;
#if VJ_DENSE_W4
                quant_q8_32_w4(blk, c, 2048u, v, xq + static_cast<uint64_t>(idx) * 2048u, xd + static_cast<uint64_t>(idx) * 64u, sub);
#else
                quant_q8_32(blk, c, 2048u, v, xq + static_cast<uint64_t>(idx) * 2048u, xd + static_cast<uint64_t>(idx) * 64u, sub);
#endif
            }
            tile_flag_sync(bar_base, wg, (tot_blk + 7u) >> 3, nwg, sense, phase0, status);
        } else {
            __shared__ float s_sum[4];
            for (uint32_t idx = wg; idx < tot; idx += nwg) {
                const uint32_t r = idx % hc_n;
                float ss = 0.0f;
                for (uint32_t c = tid; c < d; c += kThreads) {
                    const float x = mubuf_f32_glc(srd_in, (idx * d + c) << 2);
                    ss = fmaf(x, x, ss);
                }
                ss = wave_sum(ss);
                if (lane == 0u) s_sum[wave] = ss;
                __syncthreads();
                const float inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / static_cast<float>(d) + eps);
                for (uint32_t blk = hw; blk < nb_d; blk += 8u) {
                    const uint32_t c = blk * 32u + sub;
                    const float v = (c < d) ? (mubuf_f32_glc(srd_in, (idx * d + c) << 2) * inv * (nw ? nw[r * d + c] : 1.0f)) : 0.0f;
                    if (c < d) xn[idx * d + c] = v;
#if VJ_DENSE_W4
                    quant_q8_32_w4(blk, c, d, v, xq + static_cast<uint64_t>(idx) * d, xd + static_cast<uint64_t>(idx) * nb_d, sub);
#else
                    quant_q8_32(blk, c, d, v, xq + static_cast<uint64_t>(idx) * d, xd + static_cast<uint64_t>(idx) * nb_d, sub);
#endif
                }
                __syncthreads();
            }
            tile_flag_sync(bar_base, wg, tot, nwg, sense, phase0, status);
        }
    }

    // Stage B: Weight-once M-token hc_down GEMV [dn_rows, hc_n * d] (240 WGs = 100% CU saturation!)
    gemv_q8_verify_m(hc.down_w, hc.down_s, hc.xq, hc.xd, hc.li, dn_rows, hc_n * d, M, wg, nwg);
    tile_flag_sync(bar_base, wg, dn_rows, nwg, sense, phase0 + 1u, status);

    // Stage C: WEIGHT-ONCE Fused HcActScale(LDS) + hc_up + HcReduce + Q8 (+ optional F32) across bm<=4 tokens!
    // Streams up_w (2 MB/site x 81 sites = 162 MB) ONCE per 4 tokens instead of M times!
    {
        struct alignas(16) LdsHcUp {
            int8_t lq[1024];  // 4 * 256 B (or 2 * 512 B)
            float ls[32];     // 4 * 8 floats (or 2 * 16 floats)
#if VJ_DENSE_W4
            int32_t lxsum[32]; // 128 B
#endif
            float v[F32Only ? 1u : 128u];     // 4 * 32 floats (0 B wasted on F32Only GDN/GQA -> keeps LDS <= 16 KiB = 4 WGs/CU!)
        };
        __shared__ LdsHcUp s_hcu;
        auto* s_lq = s_hcu.lq;
        auto* s_ls = s_hcu.ls;
#if VJ_DENSE_W4
        auto* s_lxsum = s_hcu.lxsum;
#endif
        auto* s_v = s_hcu.v;
        const __amdgpu_buffer_rsrc_t srd_li = make_srd(hc.li);
        const __amdgpu_buffer_rsrc_t srd_w = make_srd(hc.up_w);
        const __amdgpu_buffer_rsrc_t srd_xn = make_srd(hc.xn);
        GPtr<const uint16_t> wd = as_gptr<const uint16_t>(hc.up_s);
        GPtr<float> of32 = out_f32_va ? as_gptr<float>(out_f32_va) : nullptr;
        auto* oq8 = out_q8_va ? reinterpret_cast<int8_t*>(out_q8_va) : nullptr;
        auto* osc = out_sc_va ? reinterpret_cast<float*>(out_sc_va) : nullptr;
        const uint32_t sub16 = tid & 15u, row_in_wg = tid >> 4;
        const float inv_hc = 1.0f / static_cast<float>(hc_n);
        const uint32_t bm_max = (K <= 256u) ? 4u : 2u;

        for (uint32_t m0 = 0u; m0 < M; m0 += bm_max) {
            const uint32_t bm = (M - m0 < bm_max) ? (M - m0) : bm_max;
            for (uint32_t dm = 0u; dm < bm; ++dm) {
                const uint32_t m = m0 + dm;
                for (uint32_t b = hw; b < nb_k; b += 8u) {
                    const uint32_t c = b * 32u + sub;
                    const float v = (c < K) ? vmm::hc_act_scale(mubuf_f32_glc(srd_li, (m * dn_rows + c) << 2), hc_n) : 0.0f;
                    quant_q8_32(b, c, K, v, s_lq + dm * K, s_ls + dm * nb_k, sub);
                }
            }
            __syncthreads();
#if VJ_DENSE_W4
            perm_sum_lds_w4(reinterpret_cast<uint4*>(s_lq), s_lxsum, bm * nb_k);
#endif
            if constexpr (F32Only) {
                // 240-WG 100%-thread-active F32 hc_up (8 threads/row x 4 HC streams x 8 ch/WG = 256 tiles -> 1.07x tail vs 2.13x!)
                const uint32_t t8 = sub & 7u, s = sub >> 3;
                const uint32_t tot_tiles = d >> 3;
                for (uint32_t tile = wg; tile < tot_tiles; tile += nwg) {
                    const uint32_t ch = tile * 8u + hw;
                    const uint32_t row = s * d + ch;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    if (s < hc_n && ch < d) {
#if VJ_DENSE_W4
                        const uint4* s_lq4 = reinterpret_cast<const uint4*>(s_lq);
                        for (uint32_t bk = t8; bk < nb_k; bk += 8u) {
                            const uint4 uw = xor8_w4(mubuf_x4_nt(srd_w, row * (K >> 1) + (bk << 4)));
                            const float ws = f16(wd[static_cast<uint64_t>(row) * nb_k + bk]);
                            for (uint32_t dm = 0u; dm < bm; ++dm) {
                                const uint32_t bi = dm * nb_k + bk;
                                const float p = static_cast<float>(dot32_u4_a8_ptr(uw, &s_lq4[bi * 2u], s_lxsum[bi])) * (ws * s_ls[bi]);
                                if (dm == 0u) a0 += p; else if (dm == 1u) a1 += p; else if (dm == 2u) a2 += p; else a3 += p;
                            }
                        }
#else
                        for (uint32_t t = t8; t < n16_k; t += 8u) {
                            const uint4 wv = mubuf_x4_nt(srd_w, row * K + (t << 4));
                            const uint32_t bk = t >> 1;
                            const float ws = f16(wd[static_cast<uint64_t>(row) * nb_k + bk]);
                            for (uint32_t dm = 0u; dm < bm; ++dm) {
                                const uint4 xv = *reinterpret_cast<const uint4*>(s_lq + dm * K + (t << 4));
                                int32_t dp = dot4(wv.x, xv.x); dp = dot4(wv.y, xv.y, dp); dp = dot4(wv.z, xv.z, dp); dp = dot4(wv.w, xv.w, dp);
                                const float p = static_cast<float>(dp) * (ws * s_ls[dm * nb_k + bk]);
                                if (dm == 0u) a0 += p; else if (dm == 1u) a1 += p; else if (dm == 2u) a2 += p; else a3 += p;
                            }
                        }
#endif
                    }
                    for (uint32_t dm = 0u; dm < bm; ++dm) {
                        float a = (dm == 0u) ? a0 : (dm == 1u) ? a1 : (dm == 2u) ? a2 : a3;
                        a += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(a), 0xB1, 0xF, 0xF, true));
                        a += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(a), 0x4E, 0xF, 0xF, true));
                        a += swz32<0x101F>(a);
                        float g = (t8 == 0u && s < hc_n && ch < d)
                                      ? (mubuf_f32_glc(srd_xn, ((m0 + dm) * hc_n * d + row) << 2) / (1.0f + __expf(-a)))
                                      : 0.0f;
                        g += swz32<0x201F>(g);
                        g += swz32<0x401F>(g);
                        if (sub == 0u && ch < d) of32[(m0 + dm) * d + ch] = g * inv_hc;
                    }
                }
                __syncthreads();
            } else {
                for (uint32_t blk = wg; blk < nb_d; blk += nwg) {
                    for (uint32_t mb = 0u; mb < 8u; ++mb) {
                        const uint32_t ch = blk * 32u + mb * 4u + (row_in_wg >> 2);
                        const uint32_t s = row_in_wg & 3u;
                        const uint32_t row = s * d + ch;
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        if (s < hc_n && ch < d) {
#if VJ_DENSE_W4
                            const uint4* s_lq4 = reinterpret_cast<const uint4*>(s_lq);
                            for (uint32_t bk = sub16; bk < nb_k; bk += 16u) {
                                const uint4 uw = xor8_w4(mubuf_x4_nt(srd_w, row * (K >> 1) + (bk << 4)));
                                const float ws = f16(wd[static_cast<uint64_t>(row) * nb_k + bk]);
                                for (uint32_t dm = 0u; dm < bm; ++dm) {
                                    const uint32_t bi = dm * nb_k + bk;
                                    const float p = static_cast<float>(dot32_u4_a8_ptr(uw, &s_lq4[bi * 2u], s_lxsum[bi])) * (ws * s_ls[bi]);
                                    if (dm == 0u) a0 += p; else if (dm == 1u) a1 += p; else if (dm == 2u) a2 += p; else a3 += p;
                                }
                            }
#else
                            for (uint32_t t = sub16; t < n16_k; t += 16u) {
                                const uint4 wv = mubuf_x4_nt(srd_w, row * K + (t << 4));
                                const uint32_t bk = t >> 1;
                                const float ws = f16(wd[static_cast<uint64_t>(row) * nb_k + bk]);
                                for (uint32_t dm = 0u; dm < bm; ++dm) {
                                    const uint4 xv = *reinterpret_cast<const uint4*>(s_lq + dm * K + (t << 4));
                                    int32_t dp = dot4(wv.x, xv.x); dp = dot4(wv.y, xv.y, dp); dp = dot4(wv.z, xv.z, dp); dp = dot4(wv.w, xv.w, dp);
                                    const float p = static_cast<float>(dp) * (ws * s_ls[dm * nb_k + bk]);
                                    if (dm == 0u) a0 += p; else if (dm == 1u) a1 += p; else if (dm == 2u) a2 += p; else a3 += p;
                                }
                            }
#endif
                        }
                        for (uint32_t dm = 0u; dm < bm; ++dm) {
                            float a = (dm == 0u) ? a0 : (dm == 1u) ? a1 : (dm == 2u) ? a2 : a3;
                            a += __shfl_xor(a, 8, 16); a += __shfl_xor(a, 4, 16);
                            a += __shfl_xor(a, 2, 16); a += __shfl_xor(a, 1, 16);
                            float g = (sub16 == 0u && s < hc_n && ch < d)
                                          ? (mubuf_f32_glc(srd_xn, ((m0 + dm) * hc_n * d + row) << 2) / (1.0f + __expf(-a)))
                                          : 0.0f;
                            g += __shfl_xor(g, 16, 64); g += __shfl_xor(g, 32, 64);
                            if ((tid & 63u) == 0u) s_v[dm * 32u + mb * 4u + (tid >> 6)] = g * inv_hc;
                        }
                    }
                    __syncthreads();
                    if (hw < bm) {
                        const uint32_t m = m0 + hw;
                        const uint32_t col = blk * 32u + sub;
                        const float v = s_v[hw * 32u + sub];
                        if (of32 && col < d) of32[m * d + col] = v;
                        if (oq8 && osc) quant_q8_32(blk, col, d, v, oq8 + static_cast<uint64_t>(m) * d, osc + static_cast<uint64_t>(m) * nb_d, sub);
                    }
                    __syncthreads();
                }
            }
        }
    }
    if (do_final_bar) tile_flag_sync(bar_base, wg, F32Only ? (d >> 3) : nb_d, nwg, sense, phase0 + 2u, status);
    return true;
}

// 240-WG (1 row/WG, 256 threads/row!) zero-spill direct weight-once M-token Q8/W4 GEMV for hc_down (260x8192)!
__device__ __attribute__((noinline)) void gemv_q8_verify_m(
    uint64_t w_va, uint64_t wd_va, uint64_t x_va, uint64_t xd_va, uint64_t y_va,
    uint32_t rows, uint32_t cols, uint32_t M, uint32_t wg, uint32_t nwg) {
    __shared__ float s_red[16];  // 4 waves x 4 tokens
    const uint32_t tid = fresh_tid();
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    const uint32_t ns = (cols + 31u) >> 5, n16 = cols >> 4;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
    const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(wd_va);
    GPtr<float> y = as_gptr<float>(y_va);
    // Invalidate L1D once after Stage A's tile_flag_sync so all 260 rows hit L1D cache on hc.xq (16-32 KB)!
    asm volatile("buffer_wbinvl1" ::: "memory");
    for (uint32_t r = wg; r < rows; r += nwg) {
        GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(r) * ns;
#if VJ_DENSE_W4
        const uint32_t roff = r * (cols >> 1);
        for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
            const uint32_t bm = (M - m0 < 4u) ? (M - m0) : 4u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t b = tid; b < ns; b += kThreads) {
                const uint4 uw = xor8_w4(mubuf_x4_nt(srd_w, roff + (b << 4)));
                const float ws = f16(wdr[b]);
                for (uint32_t dm = 0u; dm < bm; ++dm) {
                    const uint32_t m = m0 + dm;
                    int32_t sx = 0, dp = 0;
                    #pragma nounroll
                    for (uint32_t k = 0u; k < 2u; ++k) {
                        // hc.xq is pre-permuted by quant_q8_32_w4() (sum of bytes is permutation-invariant)!
                        const uint4 xp = mubuf_x4_cached(srd_x, m * cols + (b << 5) + (k << 4));
                        sx = dot4(0x01010101u, xp.x, sx); sx = dot4(0x01010101u, xp.y, sx);
                        sx = dot4(0x01010101u, xp.z, sx); sx = dot4(0x01010101u, xp.w, sx);
                        const uint32_t ua = k ? uw.z : uw.x, ub = k ? uw.w : uw.y;
                        dp = dot4(ua & 0x0F0F0F0Fu, xp.x, dp);
                        dp = dot4((ua >> 4) & 0x0F0F0F0Fu, xp.y, dp);
                        dp = dot4(ub & 0x0F0F0F0Fu, xp.z, dp);
                        dp = dot4((ub >> 4) & 0x0F0F0F0Fu, xp.w, dp);
                    }
                    const float xs = mubuf_f32_cached(srd_xd, (m * ns + b) << 2);
                    const float p = static_cast<float>(dp - (sx << 3)) * (ws * xs);
                    if (dm == 0u) a0 += p; else if (dm == 1u) a1 += p; else if (dm == 2u) a2 += p; else a3 += p;
                }
            }
#else
        const uint32_t roff = r * cols;
        for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
            const uint32_t bm = (M - m0 < 4u) ? (M - m0) : 4u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t t = tid; t < n16; t += kThreads) {
                const uint4 wv = mubuf_x4_nt(srd_w, roff + (t << 4));
                const uint32_t b = t >> 1;
                const float ws = f16(wdr[b]);
                for (uint32_t dm = 0u; dm < bm; ++dm) {
                    const uint32_t m = m0 + dm;
                    const uint4 xv = mubuf_x4_cached(srd_x, m * cols + (t << 4));
                    const float xs = mubuf_f32_cached(srd_xd, (m * ns + b) << 2);
                    int32_t dp = dot4(wv.x, xv.x); dp = dot4(wv.y, xv.y, dp); dp = dot4(wv.z, xv.z, dp); dp = dot4(wv.w, xv.w, dp);
                    const float p = static_cast<float>(dp) * (ws * xs);
                    if (dm == 0u) a0 += p; else if (dm == 1u) a1 += p; else if (dm == 2u) a2 += p; else a3 += p;
                }
            }
#endif
            a0 = wave_sum(a0); a1 = wave_sum(a1); a2 = wave_sum(a2); a3 = wave_sum(a3);
            if (lane == 0u) {
                s_red[wave * 4u + 0u] = a0; s_red[wave * 4u + 1u] = a1;
                s_red[wave * 4u + 2u] = a2; s_red[wave * 4u + 3u] = a3;
            }
            __syncthreads();
            if (tid < bm) {
                y[(m0 + tid) * rows + r] = s_red[tid] + s_red[4u + tid] + s_red[8u + tid] + s_red[12u + tid];
            }
            __syncthreads();
        }
    }
}

// 5-arg LDS-cached concurrent multi-matrix weight-once M-token Q8 GEMV (cols <= 4096, 0 B private!)
// Mode: 1 = Gdn(qkvz+GdnConv||ba), 2 = Gdn(ssm_out), 3 = Gqa(Q||K||V), 4 = Gqa(O)
template <uint32_t Mode>
__device__ __forceinline__ void gemv_q8_verify_lds(
    uint64_t desc_va, uint32_t M, uint32_t wg, uint32_t nwg, LdsGemvW4& s_g,
    uint32_t gdn_cfg, const uint32_t* __restrict__ status) {
    uint4* s_xq = s_g.xq;
    float* s_xd = s_g.xd;
#if VJ_DENSE_W4
    int32_t* s_xsum = s_g.xsum;
#endif
    const uint32_t tid = fresh_tid();
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    uint32_t r0 = 0u, r1 = 0u, r2 = 0u, cols = 0u;
    uint64_t x_va = 0ull, xd_va = 0ull;
    constexpr bool is_gdn_qkvz = (Mode == 1u);
    const bool gdn_batch_seq = is_gdn_qkvz && ((gdn_cfg & 0x08000000u) != 0u);
    const uint32_t gdn_tk = (is_gdn_qkvz && !gdn_batch_seq) ? ((gdn_cfg >> 28) & 3u) : 0u;
    const bool gdn_snaps = is_gdn_qkvz && !gdn_batch_seq && (((gdn_cfg & 0x80000000u) != 0u) || gdn_tk != 0u);
    constexpr bool quant_f32_in = (Mode == 1u || Mode == 3u);
    if constexpr (Mode == 1u) {
        GPtr<const GdnStraightDesc> gd = as_gptr<const GdnStraightDesc>(desc_va);
        r0 = gd->qkvz_rows; r1 = gd->ba_rows; x_va = gd->mo; xd_va = 0ull; cols = gd->hc_attn.d;
    } else if constexpr (Mode == 2u) {
        GPtr<const GdnStraightDesc> gd = as_gptr<const GdnStraightDesc>(desc_va);
        r0 = gd->hc_attn.d; x_va = gd->oq; xd_va = gd->os; cols = gd->nv * gd->dv;
    } else if constexpr (Mode == 3u) {
        GPtr<const GqaStraightDesc> qa = as_gptr<const GqaStraightDesc>(desc_va);
        const uint32_t q_dim = qa->q_heads * qa->head_dim;
        const uint32_t kv_dim = qa->kv_heads * qa->head_dim;
        r0 = qa->gated_q ? (2u * q_dim) : q_dim; r1 = kv_dim; r2 = kv_dim;
        x_va = qa->mo; xd_va = 0ull; cols = qa->hc_attn.d;
    } else {
        GPtr<const GqaStraightDesc> qa = as_gptr<const GqaStraightDesc>(desc_va);
        r0 = qa->hc_attn.d; x_va = qa->oq; xd_va = qa->os; cols = qa->q_heads * qa->head_dim;
    }
    const uint32_t nb = __builtin_amdgcn_readfirstlane(cols >> 5);
    const uint32_t n16 = __builtin_amdgcn_readfirstlane(cols >> 4);
    const uint32_t t0 = __builtin_amdgcn_readfirstlane((r0 + 7u) >> 3);
    const uint32_t t1 = __builtin_amdgcn_readfirstlane((r1 + 7u) >> 3);
    const uint32_t t2 = __builtin_amdgcn_readfirstlane((r2 + 7u) >> 3);
    const uint32_t tot_t = t0 + t1 + t2;
    const uint32_t bm_lds = (cols <= 2048u) ? 4u : 2u;

    for (uint32_t m0 = 0u; m0 < M; m0 += bm_lds) {
        const uint32_t bm = (M - m0 < bm_lds) ? (M - m0) : bm_lds;
        if (quant_f32_in) {
            const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
            auto* s_xq_i8 = reinterpret_cast<int8_t*>(s_xq);
            for (uint32_t dm = 0u; dm < bm; ++dm) {
                for (uint32_t b = hw; b < nb; b += 8u) {
                    const uint32_t c = b * 32u + sub;
                    const float v = (c < cols) ? mubuf_f32_glc(srd_x, ((m0 + dm) * cols + c) << 2) : 0.0f;
                    quant_q8_32(b, c, cols, v, s_xq_i8 + dm * cols, s_xd + dm * nb, sub);
                }
            }
        } else {
            const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
            const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
            const uint32_t tot_x16 = bm * n16;
            for (uint32_t i = tid; i < tot_x16; i += kThreads) {
                s_xq[i] = mubuf_x4_glc(srd_x, m0 * cols + (i << 4));
            }
            const uint32_t tot_nb = bm * nb;
            for (uint32_t i = tid; i < tot_nb; i += kThreads) {
                s_xd[i] = mubuf_f32_glc(srd_xd, (m0 * nb + i) << 2);
            }
        }
        __syncthreads();
#if VJ_DENSE_W4
        perm_sum_lds_w4(s_xq, s_xsum, bm * nb);
#endif
        for (uint32_t tile = wg; tile < tot_t; tile += nwg) {
            uint64_t w_va = 0ull, wd_va = 0ull, y_va = 0ull;
            uint32_t r = 0u, rows = 0u;
            if constexpr (Mode == 1u) {
                GPtr<const GdnStraightDesc> gd = as_gptr<const GdnStraightDesc>(desc_va);
                if (tile < t0) { w_va = gd->qkvz_w; wd_va = gd->qkvz_s; y_va = gd->qkvz_out; r = tile * 8u + hw; rows = r0; }
                else { w_va = gd->ba_w; wd_va = gd->ba_s; y_va = gd->ba_out; r = (tile - t0) * 8u + hw; rows = r1; }
            } else if constexpr (Mode == 2u) {
                GPtr<const GdnStraightDesc> gd = as_gptr<const GdnStraightDesc>(desc_va);
                w_va = gd->out_w; wd_va = gd->out_s; y_va = gd->mo; r = tile * 8u + hw; rows = r0;
            } else if constexpr (Mode == 3u) {
                GPtr<const GqaStraightDesc> qa = as_gptr<const GqaStraightDesc>(desc_va);
                if (tile < t0) { w_va = qa->q_w; wd_va = qa->q_s; y_va = qa->qg_out; r = tile * 8u + hw; rows = r0; }
                else if (tile < t0 + t1) { w_va = qa->k_w; wd_va = qa->k_s; y_va = qa->k_out; r = (tile - t0) * 8u + hw; rows = r1; }
                else { w_va = qa->v_w; wd_va = qa->v_s; y_va = qa->v_out; r = (tile - t0 - t1) * 8u + hw; rows = r2; }
            } else {
                GPtr<const GqaStraightDesc> qa = as_gptr<const GqaStraightDesc>(desc_va);
                w_va = qa->o_w; wd_va = qa->o_s; y_va = qa->mo; r = tile * 8u + hw; rows = r0;
            }
            if (r >= rows) continue;
            const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
            GPtr<const uint16_t> wdr = as_gptr<const uint16_t>(wd_va) + static_cast<uint64_t>(r) * nb;
            GPtr<float> y = as_gptr<float>(y_va);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#if VJ_DENSE_W4
            const uint32_t roff = r * (cols >> 1);
            for (uint32_t b = sub; b < nb; b += 64u) {
                const uint32_t b1 = b + 32u;
                const bool h1 = (b1 < nb);
                const uint4 raw0 = mubuf_x4_nt(srd_w, roff + (b << 4));
                const uint4 raw1 = h1 ? mubuf_x4_nt(srd_w, roff + (b1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
                const uint16_t rs0 = wdr[b];
                const uint16_t rs1 = h1 ? wdr[b1] : 0u;
                const uint4 uw0 = xor8_w4(raw0);
                const uint4 uw1 = h1 ? xor8_w4(raw1) : make_uint4(0u, 0u, 0u, 0u);
                const float ws0 = f16(rs0);
                const float ws1 = h1 ? f16(rs1) : 0.0f;
                for (uint32_t dm = 0u; dm < bm; ++dm) {
                    const uint32_t bi0 = dm * nb + b;
                    float p = static_cast<float>(dot32_u4_a8_ptr(uw0, &s_xq[bi0 * 2u], s_xsum[bi0])) * (ws0 * s_xd[bi0]);
                    if (h1) {
                        const uint32_t bi1 = dm * nb + b1;
                        p = fmaf(static_cast<float>(dot32_u4_a8_ptr(uw1, &s_xq[bi1 * 2u], s_xsum[bi1])), ws1 * s_xd[bi1], p);
                    }
                    if (dm == 0u) a0 += p; else if (dm == 1u) a1 += p; else if (dm == 2u) a2 += p; else a3 += p;
                }
            }
#else
            const uint32_t roff = r * cols;
            for (uint32_t t = sub; t < n16; t += 64u) {
                const uint32_t t1 = t + 32u;
                const bool h1 = (t1 < n16);
                const uint4 wv0 = mubuf_x4_nt(srd_w, roff + (t << 4));
                const uint4 wv1 = h1 ? mubuf_x4_nt(srd_w, roff + (t1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t b0 = t >> 1, b1 = t1 >> 1;
                const float ws0 = f16(wdr[b0]);
                const float ws1 = h1 ? f16(wdr[b1]) : 0.0f;
                for (uint32_t dm = 0u; dm < bm; ++dm) {
                    const uint4 xv0 = s_xq[dm * n16 + t];
                    int32_t dp0 = dot4(wv0.x, xv0.x); dp0 = dot4(wv0.y, xv0.y, dp0); dp0 = dot4(wv0.z, xv0.z, dp0); dp0 = dot4(wv0.w, xv0.w, dp0);
                    float p = static_cast<float>(dp0) * (ws0 * s_xd[dm * nb + b0]);
                    if (h1) {
                        const uint4 xv1 = s_xq[dm * n16 + t1];
                        int32_t dp1 = dot4(wv1.x, xv1.x); dp1 = dot4(wv1.y, xv1.y, dp1); dp1 = dot4(wv1.z, xv1.z, dp1); dp1 = dot4(wv1.w, xv1.w, dp1);
                        p = fmaf(static_cast<float>(dp1), ws1 * s_xd[dm * nb + b1], p);
                    }
                    if (dm == 0u) a0 += p; else if (dm == 1u) a1 += p; else if (dm == 2u) a2 += p; else a3 += p;
                }
            }
#endif
            a0 = warp32_sum(a0);
            if (bm > 1u) a1 = warp32_sum(a1);
            if (bm > 2u) a2 = warp32_sum(a2);
            if (bm > 3u) a3 = warp32_sum(a3);
            if (sub == 0u) {
                if (is_gdn_qkvz && tile < t0) {
                    GPtr<const GdnStraightDesc> gd = as_gptr<const GdnStraightDesc>(desc_va);
                    const uint32_t conv_ch = 2u * gd->nk * gd->dk + gd->nv * gd->dv;
                    if (r < conv_ch) {
                        const uint32_t K = gd->conv_k, K1 = K - 1u;
                        const uint64_t st_floats = static_cast<uint64_t>(conv_ch) * K1;
                        GPtr<const float> wc = as_gptr<const float>(gd->conv_w) + static_cast<uint64_t>(r) * K;
                        GPtr<float> st = as_gptr<float>(gd->conv_st) + static_cast<uint64_t>(r) * K1;
                        GPtr<float> cout = as_gptr<float>(gd->conv_out);
                        GPtr<float> snap = (gdn_snaps && gd->ple_pk) ? as_gptr<float>(gd->ple_pk) : nullptr;
                        if (gdn_batch_seq) {
                            const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
                            for (uint32_t dm = 0u; dm < bm; ++dm) {
                                const uint32_t m_abs = m0 + dm;
                                GPtr<float> sm = st + static_cast<uint64_t>(status[1u + m_abs] >> 24) * st_floats;
                                const float x = (dm == 0u) ? a0 : (dm == 1u) ? a1 : (dm == 2u) ? a2 : a3;
                                const float s0 = sm[0], s1 = sm[1], s2 = sm[2];
                                const float acc = fmaf(s2, w2, fmaf(s1, w1, fmaf(s0, w0, x * w3)));
                                sm[0] = s1; sm[1] = s2; sm[2] = x;
                                cout[m_abs * conv_ch + r] = acc / (1.0f + __expf(-acc));
                            }
                        } else if (K1 == 3u) {
                            float s0 = st[0], s1 = st[1], s2 = st[2];
                            const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
                            for (uint32_t dm = 0u; dm < bm; ++dm) {
                                const uint32_t m_abs = m0 + dm;
                                if (gdn_tk != 0u && snap && m_abs > 0u) {
                                    const uint32_t par = tree_parent(gdn_tk, m_abs);
                                    if (par != m_abs - 1u) {
                                        GPtr<const float> sp = snap + static_cast<uint64_t>(par) * st_floats + static_cast<uint64_t>(r) * 3u;
                                        s0 = sp[0]; s1 = sp[1]; s2 = sp[2];
                                    }
                                }
                                const float x = (dm == 0u) ? a0 : (dm == 1u) ? a1 : (dm == 2u) ? a2 : a3;
                                const float acc = fmaf(s2, w2, fmaf(s1, w1, fmaf(s0, w0, x * w3)));
                                s0 = s1; s1 = s2; s2 = x;
                                cout[m_abs * conv_ch + r] = acc / (1.0f + __expf(-acc));
                                if (snap && (m_abs + 1u) < M && m_abs < (kMaxM - 1u)) {
                                    GPtr<float> sn = snap + static_cast<uint64_t>(m_abs) * st_floats + static_cast<uint64_t>(r) * 3u;
                                    sn[0] = s0; sn[1] = s1; sn[2] = s2;
                                }
                            }
                            st[0] = s0; st[1] = s1; st[2] = s2;
                        }
                    } else {
                        for (uint32_t dm = 0u; dm < bm; ++dm) {
                            const float av = (dm == 0u) ? a0 : (dm == 1u) ? a1 : (dm == 2u) ? a2 : a3;
                            y[(m0 + dm) * rows + r] = av;
                        }
                    }
                } else {
                    for (uint32_t dm = 0u; dm < bm; ++dm) {
                        const float av = (dm == 0u) ? a0 : (dm == 1u) ? a1 : (dm == 2u) ? a2 : a3;
                        y[(m0 + dm) * rows + r] = av;
                    }
                }
            }
        }
        __syncthreads();
    }
}

__device__ __attribute__((noinline)) uint32_t ar_tile_hcpost_ss_verify_m(
    uint64_t ar_desc_va, uint64_t hc_buf_va, uint64_t inj_va, uint64_t bar_base,
    uint32_t hc_li, uint32_t cols_M, uint32_t phase_flags, uint32_t sense,
    uint32_t* status);
__device__ __attribute__((noinline)) void hc_post_verify_m(
    uint64_t hc_buf_va, uint64_t mo_va, uint64_t inj_va,
    uint32_t hc, uint32_t cols, uint32_t li_stride,
    uint32_t M, uint32_t wg, uint32_t nwg);
__device__ __attribute__((noinline)) void hc_post_ss_verify_m(
    uint64_t hc_buf_va, uint64_t mo_va, uint64_t inj_va, uint64_t ss_va,
    uint32_t hc_li, uint32_t cols_M, uint32_t wg, uint32_t nwg);

}  // namespace

// ============================================================================
// Straight-Line M-Token LM Head Verify Super-Kernel (M = 1..12, 240 WGs)
//   Optional HC pre-mix -> Weight-once M-token LM Head GEMV with in-register
//   argmax (ZERO logits HBM write!) -> writes [row0+idx, float_as_uint(val)]
//   per token directly to d->out_next (s.batch_toks_va).
// ============================================================================
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_head_verify_straight(const HeadStraightDesc* __restrict__ d,
                                uint32_t M,
                                uint32_t sense_cfg,
                                uint32_t* __restrict__ status) {
    const bool has_prev_ss = (sense_cfg & 0x40000000u) != 0u;
    const bool last_top2_only = (sense_cfg & 0x20000000u) != 0u;
    const uint32_t sense = sense_cfg & 0x07ffffffu;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    __shared__ alignas(16) uint4 s_hq[512];  // 8192 B (shared with hc_pre_verify -> <= 12 KB total LDS!)
    __shared__ float s_hd[256];              // 1024 B
    asm volatile("buffer_wbinvl1" ::: "memory");
    VJ_VPROF_BAR(&d->bar_base, 0u, wg, tid);

    if (d->hc_out.hc > 1u) {
        const uint64_t prev_ss_va = (has_prev_ss && d->hc_out.d == 2048u && M * d->hc_out.hc <= 48u)
                                        ? (d->bar_base + 10ull * 128ull)
                                        : 0ull;
        if (!hc_pre_verify<false>(d->hc_out, d->hc_buf, d->eps, 0ull, d->hcq, d->hcs,
                           d->bar_base, 1u, M, sense, wg, nwg, tid, status, d->vocab_local > 0u, false, prev_ss_va)) return;
    }
    if (d->vocab_local == 0u) return;

    // Weight-once LDS-cached M-token LM Head GEMV with in-register argmax (ZERO logits HBM2 traffic!)
    const uint32_t rows = d->vocab_local, cols = d->d;
    const uint32_t nb = cols >> 5, n16 = cols >> 4;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(d->lm_w);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(d->hcq);
    const __amdgpu_buffer_rsrc_t srd_xd = make_srd(d->hcs);
    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(d->lm_s);
    GPtr<float> pval = as_gptr<float>(d->part_val);
    GPtr<uint32_t> pidx = as_gptr<uint32_t>(d->part_idx);
    __shared__ float s_bv[16];
    __shared__ uint32_t s_bi[16];
#if VJ_DENSE_W4
    __shared__ int32_t s_hsum[256];
#endif
    if (last_top2_only) {
        const uint32_t m_last = M - 1u;
        for (uint32_t i = tid; i < n16; i += kThreads)
            s_hq[i] = mubuf_x4_glc(srd_x, m_last * cols + (i << 4));
        for (uint32_t i = tid; i < nb; i += kThreads)
            s_hd[i] = mubuf_f32_glc(srd_xd, (m_last * nb + i) << 2);
        __syncthreads();
#if VJ_DENSE_W4
        perm_sum_lds_w4(s_hq, s_hsum, nb);
#endif
        float bv = -INFINITY, bv2 = -INFINITY;
        uint32_t bi = 0xffffffffu, bi2 = 0xffffffffu;
        for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
            GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(r) * nb;
            float a = 0.0f;
#if VJ_DENSE_W4
            const uint32_t roff = r * (cols >> 1);
            for (uint32_t b = sub; b < nb; b += 32u) {
                const uint4 u0 = xor8_w4(mubuf_x4_nt(srd_w, roff + (b << 4)));
                a = fmaf(static_cast<float>(dot32_u4_a8_ptr(u0, &s_hq[b * 2u], s_hsum[b])), f16(wdr[b]) * s_hd[b], a);
            }
#else
            const uint32_t roff = r * cols;
            for (uint32_t t = sub; t < n16; t += 32u) {
                const uint4 w0 = mubuf_x4_nt(srd_w, roff + (t << 4));
                const uint4 x0 = s_hq[t];
                const uint32_t b = t >> 1;
                int32_t d0 = dot4(w0.x, x0.x); d0 = dot4(w0.y, x0.y, d0); d0 = dot4(w0.z, x0.z, d0); d0 = dot4(w0.w, x0.w, d0);
                a = fmaf(static_cast<float>(d0), f16(wdr[b]) * s_hd[b], a);
            }
#endif
            a = warp32_sum(a);
            if (sub == 0u) {
                if (a > bv || (a == bv && r < bi)) { bv2 = bv; bi2 = bi; bv = a; bi = r; }
                else if (a > bv2 || (a == bv2 && r < bi2)) { bv2 = a; bi2 = r; }
            }
        }
        if (sub == 0u) { s_bv[hw] = bv; s_bi[hw] = bi; s_bv[8u + hw] = bv2; s_bi[8u + hw] = bi2; }
        __syncthreads();
        if (tid == 0u) {
            float gv = -INFINITY, gv2 = -INFINITY;
            uint32_t gi = 0xffffffffu, gi2 = 0xffffffffu;
            for (uint32_t k = 0u; k < 16u; ++k) {
                const float cv = s_bv[k];
                const uint32_t ci = s_bi[k];
                if (ci == 0xffffffffu) continue;
                if (cv > gv || (cv == gv && ci < gi)) { gv2 = gv; gi2 = gi; gv = cv; gi = ci; }
                else if (ci != gi && (cv > gv2 || (cv == gv2 && ci < gi2))) { gv2 = cv; gi2 = ci; }
            }
            pval[wg] = gv; pidx[wg] = gi;
            pval[nwg + wg] = gv2; pidx[nwg + wg] = gi2;
        }
        tile_flag_sync(d->bar_base, wg, nwg, nwg, sense, 4u, status);
        if (wg == 0u) {
            const __amdgpu_buffer_rsrc_t srd_pv = make_srd(d->part_val);
            const __amdgpu_buffer_rsrc_t srd_pi = make_srd(d->part_idx);
            float tv = -INFINITY, tv2 = -INFINITY;
            uint32_t ti = 0xffffffffu, ti2 = 0xffffffffu;
            const uint32_t n2 = nwg * 2u;
            for (uint32_t i = tid; i < n2; i += kThreads) {
                const float v = mubuf_f32_glc(srd_pv, i << 2);
                const uint32_t idx = __builtin_amdgcn_raw_buffer_load_b32(srd_pi, i << 2, 0, 1);
                if (idx == 0xffffffffu) continue;
                if (v > tv || (v == tv && idx < ti)) { tv2 = tv; ti2 = ti; tv = v; ti = idx; }
                else if (idx != ti && (v > tv2 || (v == tv2 && idx < ti2))) { tv2 = v; ti2 = idx; }
            }
            #pragma unroll
            for (uint32_t off = 32u; off > 0u; off >>= 1) {
                const float ov1 = __shfl_xor(tv, off, 64), ov2 = __shfl_xor(tv2, off, 64);
                const uint32_t oi1 = __shfl_xor(ti, off, 64), oi2 = __shfl_xor(ti2, off, 64);
                if (oi1 != 0xffffffffu) {
                    if (ov1 > tv || (ov1 == tv && oi1 < ti)) { tv2 = tv; ti2 = ti; tv = ov1; ti = oi1; }
                    else if (oi1 != ti && (ov1 > tv2 || (ov1 == tv2 && oi1 < ti2))) { tv2 = ov1; ti2 = oi1; }
                }
                if (oi2 != 0xffffffffu && oi2 != ti && (ov2 > tv2 || (ov2 == tv2 && oi2 < ti2))) { tv2 = ov2; ti2 = oi2; }
            }
            if (lane == 0u) { s_bv[wave] = tv; s_bi[wave] = ti; s_bv[4u + wave] = tv2; s_bi[4u + wave] = ti2; }
            __syncthreads();
            if (tid == 0u) {
                float gv = -INFINITY, gv2 = -INFINITY;
                uint32_t gi = 0xffffffffu, gi2 = 0xffffffffu;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const float cv = s_bv[w];
                    const uint32_t ci = s_bi[w];
                    if (ci == 0xffffffffu) continue;
                    if (cv > gv || (cv == gv && ci < gi)) { gv2 = gv; gi2 = gi; gv = cv; gi = ci; }
                    else if (ci != gi && (cv > gv2 || (cv == gv2 && ci < gi2))) { gv2 = cv; gi2 = ci; }
                }
                GPtr<uint32_t> out_pairs = as_gptr<uint32_t>(d->out_next);
                out_pairs[0] = (gi == 0xffffffffu) ? 0xffffffffu : (d->row0 + gi);
                out_pairs[1] = __float_as_uint(gv);
                out_pairs[2] = (gi2 == 0xffffffffu) ? 0xffffffffu : (d->row0 + gi2);
                out_pairs[3] = __float_as_uint(gv2);
            }
        }
        return;
    }
    const uint32_t bm_max = (cols <= 2048u) ? 4u : 2u;

    for (uint32_t m0 = 0u; m0 < M; m0 += bm_max) {
        const uint32_t bm = (M - m0 < bm_max) ? (M - m0) : bm_max;
        const uint32_t tot_x16 = bm * n16;
        for (uint32_t i = tid; i < tot_x16; i += kThreads) {
            const uint32_t dm = i / n16, t = i % n16;
            s_hq[i] = mubuf_x4_glc(srd_x, (m0 + dm) * cols + (t << 4));
        }
        const uint32_t tot_nb = bm * nb;
        for (uint32_t i = tid; i < tot_nb; i += kThreads) {
            const uint32_t dm = i / nb, b = i % nb;
            s_hd[i] = mubuf_f32_glc(srd_xd, ((m0 + dm) * nb + b) << 2);
        }
        __syncthreads();
#if VJ_DENSE_W4
        perm_sum_lds_w4(s_hq, s_hsum, tot_nb);
#endif
        float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
        uint32_t bi0 = 0xffffffffu, bi1 = 0xffffffffu, bi2 = 0xffffffffu, bi3 = 0xffffffffu;
        for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
            GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(r) * nb;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#if VJ_DENSE_W4
            const uint32_t roff = r * (cols >> 1);
            for (uint32_t b = sub; b < nb; b += 32u) {
                const uint4 u0 = xor8_w4(mubuf_x4_nt(srd_w, roff + (b << 4)));
                const float ws = f16(wdr[b]);
                for (uint32_t dm = 0u; dm < bm; ++dm) {
                    const uint32_t bi = dm * nb + b;
                    const float p = static_cast<float>(dot32_u4_a8_ptr(u0, &s_hq[bi * 2u], s_hsum[bi])) * (ws * s_hd[bi]);
                    if (dm == 0u) a0 += p; else if (dm == 1u) a1 += p; else if (dm == 2u) a2 += p; else a3 += p;
                }
            }
#else
            const uint32_t roff = r * cols;
            for (uint32_t t = sub; t < n16; t += 32u) {
                const uint4 w0 = mubuf_x4_nt(srd_w, roff + (t << 4));
                const uint32_t b = t >> 1;
                const float ws = f16(wdr[b]);
                for (uint32_t dm = 0u; dm < bm; ++dm) {
                    const uint4 x0 = s_hq[dm * n16 + t];
                    int32_t d0 = dot4(w0.x, x0.x); d0 = dot4(w0.y, x0.y, d0); d0 = dot4(w0.z, x0.z, d0); d0 = dot4(w0.w, x0.w, d0);
                    const float p = static_cast<float>(d0) * (ws * s_hd[dm * nb + b]);
                    if (dm == 0u) a0 += p; else if (dm == 1u) a1 += p; else if (dm == 2u) a2 += p; else a3 += p;
                }
            }
#endif
            for (uint32_t dm = 0u; dm < bm; ++dm) {
                float av = (dm == 0u) ? a0 : (dm == 1u) ? a1 : (dm == 2u) ? a2 : a3;
                av = warp32_sum(av);
                if (sub == 0u) {
                    if (dm == 0u && (av > bv0 || (av == bv0 && r < bi0))) { bv0 = av; bi0 = r; }
                    else if (dm == 1u && (av > bv1 || (av == bv1 && r < bi1))) { bv1 = av; bi1 = r; }
                    else if (dm == 2u && (av > bv2 || (av == bv2 && r < bi2))) { bv2 = av; bi2 = r; }
                    else if (dm == 3u && (av > bv3 || (av == bv3 && r < bi3))) { bv3 = av; bi3 = r; }
                }
            }
        }
        for (uint32_t dm = 0u; dm < bm; ++dm) {
            if (sub == 0u) {
                s_bv[hw] = (dm == 0u) ? bv0 : (dm == 1u) ? bv1 : (dm == 2u) ? bv2 : bv3;
                s_bi[hw] = (dm == 0u) ? bi0 : (dm == 1u) ? bi1 : (dm == 2u) ? bi2 : bi3;
            }
            __syncthreads();
            if (tid == 0u) {
                float gv = s_bv[0]; uint32_t gi = s_bi[0];
                for (uint32_t k = 1u; k < 8u; ++k)
                    if (s_bv[k] > gv || (s_bv[k] == gv && s_bi[k] < gi)) { gv = s_bv[k]; gi = s_bi[k]; }
                pval[(m0 + dm) * nwg + wg] = gv;
                pidx[(m0 + dm) * nwg + wg] = gi;
            }
            __syncthreads();
        }
    }
    tile_flag_sync(d->bar_base, wg, nwg, nwg, sense, 4u, status);

    // Final per-token reduction across nwg partials (1 WG per token!)
    if (wg < M) {
        const uint32_t m = wg;
        const __amdgpu_buffer_rsrc_t srd_pv = make_srd(d->part_val);
        const __amdgpu_buffer_rsrc_t srd_pi = make_srd(d->part_idx);
        float bv = -INFINITY; uint32_t bi = 0xffffffffu;
        for (uint32_t i = tid; i < nwg; i += kThreads) {
            const float v = mubuf_f32_glc(srd_pv, (m * nwg + i) << 2);
            const uint32_t idx = __builtin_amdgcn_raw_buffer_load_b32(srd_pi, (m * nwg + i) << 2, 0, 1);
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        }
        #pragma unroll
        for (uint32_t off = 32u; off > 0u; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 64);
            const uint32_t oi = __shfl_xor(bi, off, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { s_bv[wave] = bv; s_bi[wave] = bi; }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_bv[0]; uint32_t gi = s_bi[0];
            for (uint32_t w = 1u; w < 4u; ++w)
                if (s_bv[w] > gv || (s_bv[w] == gv && s_bi[w] < gi)) { gv = s_bv[w]; gi = s_bi[w]; }
            GPtr<uint32_t> out_pairs = as_gptr<uint32_t>(d->out_next);
            out_pairs[2u * m] = d->row0 + gi;
            out_pairs[2u * m + 1u] = __float_as_uint(gv);
        }
    }
    VJ_VPROF_BAR(&d->bar_base, 15u, wg, tid);
}

// ============================================================================
// Straight-Line M-Token GDN Block Verify Super-Kernel (M = 1..12, 240 WGs)
//   Replaces all 29 non-PLE GDN bytecode verify launches (layers 1..39):
//   hc_attn -> (qkvz || ba) -> GdnConv -> VGPR-resident GdnDelta (+LumoTree)
//   -> GatedNorm+Q8 -> ssm_out -> BAR0 ArTile -> HcPost -> hc_ffn!
// ============================================================================
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_gdn_verify_straight(const GdnStraightDesc* __restrict__ d,
                               uint32_t M,
                               uint32_t cfg_sense,
                               uint32_t* __restrict__ status) {
    // cfg_sense: bit 31 = save_snaps, bit 30 = has_prev_ss, bits 28..29 = tree_kind (0=chain,1=fan3,2=tree5,3=tree7), bit 27 = batch_seq, bits 0..26 = sense
    const uint32_t sense = cfg_sense & 0x07ffffffu;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    const uint64_t d_va = reinterpret_cast<uint64_t>(d);
    asm volatile("buffer_wbinvl1" ::: "memory");
    VJ_VPROF_BAR(&d->bar_base, 0u, wg, tid);

    // 1. 240-WG HC Attn Pre-Mix -> F32 d->mo (phases 1, 2, 3)
    if (d->hc_attn.hc > 1u) {
        const uint64_t prev_ss_va = (((cfg_sense & 0x40000000u) != 0u) && d->hc_attn.d == 2048u && M * d->hc_attn.hc <= 48u)
                                        ? (d->bar_base + 10ull * 128ull)
                                        : 0ull;
        if (!hc_pre_verify(d->hc_attn, d->hc_buf, d->eps, d->mo, 0ull, 0ull,
                           d->bar_base, 1u, M, sense, wg, nwg, tid, status, true, true, prev_ss_va)) return;
    }

    // 2. FUSED (qkvz + GdnConv + LumoTree snap) || ba GEMVs (phase 4)
    __shared__ LdsGemvW4 s_gemv;
    gemv_q8_verify_lds<1u>(d_va, M, wg, nwg, s_gemv, cfg_sense, status);
    tile_flag_sync(d->bar_base, wg, nwg, nwg, sense, 4u, status);

    // 4. Outer-e VGPR-resident GdnDelta across M tokens (8-row/WG float4 nontemporal when dk==128 && (dv&7)==0 -> 176 WGs <= 240, ZERO 2x tail!)
    {
        const bool batch_seq = (cfg_sense & 0x08000000u) != 0u;
        const bool save_snaps = (cfg_sense & 0x80000000u) != 0u;
        const uint32_t tree_kind = batch_seq ? 0u : ((cfg_sense >> 28) & 3u);
        const uint32_t dk = __builtin_amdgcn_readfirstlane(d->dk);
        const uint32_t dv = __builtin_amdgcn_readfirstlane(d->dv);
        const uint32_t nk = __builtin_amdgcn_readfirstlane(d->nk);
        const uint32_t nv = __builtin_amdgcn_readfirstlane(d->nv);
        const uint32_t total = __builtin_amdgcn_readfirstlane(nv * dv);
        const uint32_t conv_ch = __builtin_amdgcn_readfirstlane(2u * nk * dk + total);
        const float q_scale = rsqrtf(static_cast<float>(dv));
        const __amdgpu_buffer_rsrc_t srd_conv = make_srd(d->conv_out);
        const __amdgpu_buffer_rsrc_t srd_ba = make_srd(d->ba_out);

        if (dk == 128u && (dv & 7u) == 0u) {
            typedef float f32x4 __attribute__((ext_vector_type(4)));
            __shared__ float4 s_q4[32];
            __shared__ float4 s_k4[32];
            __shared__ uint32_t s_sid_m;
            for (uint32_t e_base = wg * 8u; e_base < total; e_base += nwg * 8u) {
                const uint32_t h = e_base / dv;
                const uint32_t kh = h % nk;
                const uint32_t e = e_base + hw;
                const bool act_e = (e < total);
                f32x4 s4 = (act_e && !batch_seq)
                    ? __builtin_nontemporal_load(reinterpret_cast<GPtr<f32x4>>(as_gptr<float>(d->gdn_st) + static_cast<uint64_t>(e) * 128u) + sub)
                    : f32x4{0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t m = 0u; m < M; ++m) {
                    const uint32_t c_base = m * conv_ch;
                    if (batch_seq && tid == 0u) s_sid_m = status[1u + m] >> 24;
                    if (hw < 2u) {
                        const uint32_t bc = c_base + (hw == 0u ? kh : (nk + kh)) * 128u + sub * 4u;
                        float4 v4 = mubuf_f32x4_glc(srd_conv, bc << 2);
                        const float sq = warp32_sum(fmaf(v4.x, v4.x, fmaf(v4.y, v4.y, fmaf(v4.z, v4.z, v4.w * v4.w))));
                        const float inv = vmm::l2_inv(sq, d->eps);
                        v4.x *= inv; v4.y *= inv; v4.z *= inv; v4.w *= inv;
                        if (hw == 0u) s_q4[sub] = v4; else s_k4[sub] = v4;
                    }
                    __syncthreads();
                    if (act_e) {
                        if (batch_seq) {
                            GPtr<f32x4> sm4 = reinterpret_cast<GPtr<f32x4>>(as_gptr<float>(d->gdn_st) + (static_cast<uint64_t>(s_sid_m) * total + e) * 128u);
                            s4 = __builtin_nontemporal_load(sm4 + sub);
                        } else if (tree_kind != 0u && d->ple_pv && m > 0u) {
                            const uint32_t par = tree_parent(tree_kind, m);
                            if (par != m - 1u) {
                                GPtr<const f32x4> sn4_p = reinterpret_cast<GPtr<const f32x4>>(as_gptr<const float>(d->ple_pv) + (static_cast<uint64_t>(par) * total + e) * 128u);
                                s4 = __builtin_nontemporal_load(sn4_p + sub);
                            }
                        }
                        const uint32_t ba_base = m * d->ba_rows;
                        const float alpha_v = mubuf_f32_glc(srd_ba, (ba_base + nv + h) << 2);
                        const float beta_v  = mubuf_f32_glc(srd_ba, (ba_base + h) << 2);
                        const float gv = __expf(vmm::softplus(alpha_v + as_gptr<const float>(d->dt_bias)[h]) * as_gptr<const float>(d->a_arr)[h]);
                        const float bv = vmm::sigmoid(beta_v);
                        const float v_val = mubuf_f32_glc(srd_conv, (c_base + 2u * nk * 128u + e) << 2);
                        s4[0] *= gv; s4[1] *= gv; s4[2] *= gv; s4[3] *= gv;
                        const float4 k4 = s_k4[sub];
                        const float pred = warp32_sum(fmaf(s4[0], k4.x, fmaf(s4[1], k4.y, fmaf(s4[2], k4.z, s4[3] * k4.w))));
                        const float delta = (v_val - pred) * bv;
                        s4[0] = fmaf(k4.x, delta, s4[0]);
                        s4[1] = fmaf(k4.y, delta, s4[1]);
                        s4[2] = fmaf(k4.z, delta, s4[2]);
                        s4[3] = fmaf(k4.w, delta, s4[3]);
                        if (batch_seq) {
                            GPtr<f32x4> sm4 = reinterpret_cast<GPtr<f32x4>>(as_gptr<float>(d->gdn_st) + (static_cast<uint64_t>(s_sid_m) * total + e) * 128u);
                            __builtin_nontemporal_store(s4, sm4 + sub);
                        } else if (save_snaps && d->ple_pv && (m + 1u) < M && m < (kMaxM - 1u)) {
                            GPtr<f32x4> sn4 = reinterpret_cast<GPtr<f32x4>>(as_gptr<float>(d->ple_pv) + (static_cast<uint64_t>(m) * total + e) * 128u);
                            __builtin_nontemporal_store(s4, sn4 + sub);
                        }
                        const float4 q4 = s_q4[sub];
                        const float o = warp32_sum(fmaf(s4[0], q4.x, fmaf(s4[1], q4.y, fmaf(s4[2], q4.z, s4[3] * q4.w)))) * q_scale;
                        if (sub == 0u) as_gptr<float>(d->gdn_out)[m * total + e] = o;
                    }
                    __syncthreads();
                }
                if (act_e && !batch_seq) {
                    __builtin_nontemporal_store(s4, reinterpret_cast<GPtr<f32x4>>(as_gptr<float>(d->gdn_st) + static_cast<uint64_t>(e) * 128u) + sub);
                }
            }
        }
#if !VJ_DENSE_W4
        else {
            GPtr<const float> dtb = as_gptr<const float>(d->dt_bias);
            GPtr<const float> aa = as_gptr<const float>(d->a_arr);
            GPtr<float> gdn_st_p = as_gptr<float>(d->gdn_st);
            GPtr<float> gdn_out_p = as_gptr<float>(d->gdn_out);
            const uint32_t w_u = __builtin_amdgcn_readfirstlane(wave);
            for (uint32_t e_v = wg * 4u + w_u; e_v < total; e_v += nwg * 4u) {
                const uint32_t e = __builtin_amdgcn_readfirstlane(e_v);
                const uint32_t h = __builtin_amdgcn_readfirstlane(e / dv);
                const uint32_t kh = __builtin_amdgcn_readfirstlane(h % nk);
                GPtr<float> s_ptr = gdn_st_p + static_cast<uint64_t>(e) * dk;
                float s0 = (lane < dk) ? s_ptr[lane] : 0.0f;
                float s1 = (lane + 64u < dk) ? s_ptr[lane + 64u] : 0.0f;
                for (uint32_t m = 0u; m < M; ++m) {
                    const uint32_t c_base = m * conv_ch;
                    const uint32_t ba_base = m * d->ba_rows;
                    const float alpha_v = mubuf_f32_glc(srd_ba, (ba_base + nv + h) << 2);
                    const float beta_v  = mubuf_f32_glc(srd_ba, (ba_base + h) << 2);
                    const float gv = __expf(vmm::softplus(alpha_v + dtb[h]) * aa[h]);
                    const float bv = vmm::sigmoid(beta_v);
                    const uint32_t k_off = c_base + (nk + kh) * dk;
                    float k0 = (lane < dk) ? mubuf_f32_glc(srd_conv, (k_off + lane) << 2) : 0.0f;
                    float k1 = (lane + 64u < dk) ? mubuf_f32_glc(srd_conv, (k_off + lane + 64u) << 2) : 0.0f;
                    const float k_inv = vmm::l2_inv(wave_sum(fmaf(k0, k0, k1 * k1)), d->eps);
                    k0 *= k_inv; k1 *= k_inv;
                    s0 *= gv; s1 *= gv;
                    const float v_val = mubuf_f32_glc(srd_conv, (c_base + 2u * nk * dk + e) << 2);
                    const float delta = (v_val - wave_sum(fmaf(s0, k0, s1 * k1))) * bv;
                    if (lane < dk) s0 = fmaf(k0, delta, s0);
                    if (lane + 64u < dk) s1 = fmaf(k1, delta, s1);
                    if (save_snaps && d->ple_pv && (m + 1u) < M && m < (kMaxM - 1u)) {
                        GPtr<float> sn = as_gptr<float>(d->ple_pv) + (static_cast<uint64_t>(m) * total + e) * dk;
                        if (lane < dk) sn[lane] = s0;
                        if (lane + 64u < dk) sn[lane + 64u] = s1;
                    }
                    const uint32_t q_off = c_base + kh * dk;
                    const float q0 = (lane < dk) ? mubuf_f32_glc(srd_conv, (q_off + lane) << 2) : 0.0f;
                    const float q1 = (lane + 64u < dk) ? mubuf_f32_glc(srd_conv, (q_off + lane + 64u) << 2) : 0.0f;
                    const float q_inv = vmm::l2_inv(wave_sum(fmaf(q0, q0, q1 * q1)), d->eps) * q_scale;
                    const float o = wave_sum(fmaf(s0, q0, s1 * q1)) * q_inv;
                    if (lane == 0u) gdn_out_p[m * total + e] = o;
                }
                if (lane < dk) s_ptr[lane] = s0;
                if (lane + 64u < dk) s_ptr[lane + 64u] = s1;
            }
        }
#endif
    }
    // 5. Single-copy Fused GatedNorm + Q8 onto 16th WG per head (deletes 29 full-chip tile_flag_sync(5u) barriers on TP=3!)
    {
        const uint32_t p0 = d->nv, p1 = d->dv;
        if (p1 != 128u) { if (tid == 0u && status) atomicOr(status, 1u); return; }
        const bool fuse_gn = (d->dk == 128u && p0 <= 48u && (p0 * 128u) <= nwg * 8u);
        uint32_t gn_beg = 0u, gn_end = 0u, gn_step = 1u;
        if (fuse_gn) {
            __shared__ uint32_t s_last_h;
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __threadfence();
            __syncthreads();
            if (tid == 0u) {
                s_last_h = (wg < p0 * 16u && ((__atomic_fetch_add(as_gptr<uint32_t>(d->bar_base + 48ull) + (wg >> 4), 1u, __ATOMIC_RELAXED) & 15u) == 15u)) ? 1u : 0u;
            }
            __syncthreads();
            if (s_last_h) { gn_beg = wave * p0 + (wg >> 4); gn_end = M * p0; gn_step = 4u * p0; }
        } else {
            tile_flag_sync(d->bar_base, wg, (d->dk == 128u && (d->dv & 7u) == 0u) ? ((d->nv * d->dv + 7u) >> 3) : nwg, nwg, sense, 5u, status);
            gn_beg = wg * 4u + wave; gn_end = M * p0; gn_step = nwg * 4u;
        }
        const uint32_t z_off = 2u * d->nk * d->dk + p0 * 128u;
        const __amdgpu_buffer_rsrc_t srd_x = make_srd(d->gdn_out);
        const __amdgpu_buffer_rsrc_t srd_z = make_srd(d->qkvz_out);
        GPtr<const float> nw = d->ssm_nw ? as_gptr<const float>(d->ssm_nw) : nullptr;
        auto* oq = reinterpret_cast<int8_t*>(d->oq);
        auto* os = reinterpret_cast<float*>(d->os);
        const uint32_t hw_in_w = lane >> 5;
        for (uint32_t idx = gn_beg; idx < gn_end; idx += gn_step) {
            const uint32_t m = idx / p0, r = idx % p0;
            const float x0 = mubuf_f32_glc(srd_x, (idx * 128u + lane) << 2);
            const float x1 = mubuf_f32_glc(srd_x, (idx * 128u + lane + 64u) << 2);
            const float inv = vmm::rms_inv(wave_sum(fmaf(x0, x0, x1 * x1)), 128u, d->eps);
            const uint32_t zb = m * d->qkvz_rows + z_off + r * 128u;
            const float g0 = mubuf_f32_glc(srd_z, (zb + lane) << 2);
            const float g1 = mubuf_f32_glc(srd_z, (zb + lane + 64u) << 2);
            const float a0 = d->silu_gate ? (g0 / (1.0f + __expf(-g0))) : (1.0f / (1.0f + __expf(-g0)));
            const float a1 = d->silu_gate ? (g1 / (1.0f + __expf(-g1))) : (1.0f / (1.0f + __expf(-g1)));
            const float v0 = nw ? (x0 * inv * nw[lane] * a0) : (x0 * a0);
            const float v1 = nw ? (x1 * inv * nw[lane + 64u] * a1) : (x1 * a1);
            int8_t* oqr = oq + static_cast<uint64_t>(idx) * 128u;
            float* osr = os + static_cast<uint64_t>(idx) * 4u;
            quant_q8_32(hw_in_w, lane, 128u, v0, oqr, osr, sub);
            quant_q8_32(2u + hw_in_w, lane + 64u, 128u, v1, oqr, osr, sub);
            if (!nw && sub == 0u) { osr[hw_in_w] *= inv; osr[2u + hw_in_w] *= inv; }
        }
        tile_flag_sync(d->bar_base, wg, fuse_gn ? (p0 * 16u) : ((M * p0 + 3u) >> 2), nwg, sense, 6u, status);
    }

    // 6+7+8. Weight-once LDS-cached ssm_out GEMV (2x block prefetch) + Fused 4-Wave AR/HcPost/8-seg SS!
    gemv_q8_verify_lds<2u>(d_va, M, wg, nwg, s_gemv);
    tile_flag_sync(d->bar_base, wg, nwg, nwg, sense, 7u, status);

    const uint32_t ss_mode = (d->hc_ffn.hc > 1u && d->hc_attn.d == 2048u && M * d->hc_attn.hc <= 48u) ? 1u : 0u;
    const uint64_t ss_va = ss_mode ? (d->bar_base + 10ull * 128ull) : 0ull;
    const uint64_t inj_va = d->hc_attn.li + static_cast<uint64_t>(d->hc_attn.hc_rank) * 4ull;
    const uint32_t hc_li = ((d->hc_attn.hc_rank + d->hc_attn.hc) << 8) | d->hc_attn.hc;
    const uint32_t cols_M = (d->hc_attn.d << 8) | M;
    if (d->ar_desc != 0ull) {
        const uint32_t rc = ar_tile_hcpost_ss_verify_m(d->ar_desc, d->hc_buf, inj_va, d->bar_base, hc_li, cols_M,
                8u | 0x10u | (ss_mode << 6), sense, status);
        if (rc == 0u) return;
        if (rc == 2u) {
            hc_post_ss_verify_m(d->hc_buf, d->mo, inj_va, ss_va, hc_li, cols_M, wg, nwg);
            tile_flag_sync(d->bar_base, wg, ss_va ? (M * d->hc_attn.hc * 8u) : nwg, nwg, sense, 9u, status);
        }
    } else {
        hc_post_ss_verify_m(d->hc_buf, d->mo, inj_va, ss_va, hc_li, cols_M, wg, nwg);
        tile_flag_sync(d->bar_base, wg, ss_va ? (M * d->hc_attn.hc * 8u) : nwg, nwg, sense, 9u, status);
    }

    // 9. 240-WG HC FFN Pre-Mix -> F32 d->fcur ONLY (phases 10, 11)
    if (d->hc_ffn.hc > 1u) {
        hc_pre_verify(d->hc_ffn, d->hc_buf, d->eps, d->fcur, 0ull, 0ull,
                      d->bar_base, 10u, M, sense, wg, nwg, tid, status, false, true, ss_va);
    }
    VJ_VPROF_BAR(&d->bar_base, 15u, wg, tid);
}

// ============================================================================
// Straight-Line M-Token GQA Block Verify Super-Kernel (M = 1..12, 240 WGs)
//   Replaces all 10 GQA attention bytecode verify launches:
//   hc_attn -> weight-once (Q, K, V) -> QkNormRopeKv -> PagedKvStore
//   -> causal FlashDecodeGqa -> GatedNorm+Q8 -> weight-once O -> ArTile -> HcPost -> hc_ffn!
// ============================================================================
extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_gqa_verify_straight(const GqaStraightDesc* __restrict__ d,
                               uint32_t M,
                               uint32_t pos0,
                               uint32_t sense_cfg,
                               uint32_t /*pad*/,
                               uint32_t* __restrict__ status) {
    const bool has_prev_ss = (sense_cfg & 0x40000000u) != 0u;
    const bool batch_seq = (sense_cfg & 0x08000000u) != 0u;
    const uint32_t tree_kind = batch_seq ? 0u : ((sense_cfg >> 28) & 3u);
    const uint32_t sense = sense_cfg & 0x07ffffffu;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    const uint32_t q_dim = d->q_heads * d->head_dim;
    const uint32_t kv_dim = d->kv_heads * d->head_dim;
    const uint32_t q_rows = d->gated_q ? (2u * q_dim) : q_dim;
    const uint64_t d_va = reinterpret_cast<uint64_t>(d);
    asm volatile("buffer_wbinvl1" ::: "memory");
    VJ_VPROF_BAR(&d->bar_base, 0u, wg, tid);

    // 1. 240-WG HC Attn Pre-Mix -> F32 d->mo (phases 1, 2, 3)
    if (d->hc_attn.hc > 1u) {
        const uint64_t prev_ss_va = (has_prev_ss && d->hc_attn.d == 2048u && M * d->hc_attn.hc <= 48u)
                                        ? (d->bar_base + 10ull * 128ull)
                                        : 0ull;
        if (!hc_pre_verify(d->hc_attn, d->hc_buf, d->eps, d->mo, 0ull, 0ull,
                           d->bar_base, 1u, M, sense, wg, nwg, tid, status, true, true, prev_ss_va)) return;
    }

    // 2. Concurrent LDS-cached weight-once Q || K || V GEMVs (phase 4)
    __shared__ LdsGemvW4 s_gemv;
    gemv_q8_verify_lds<3u>(d_va, M, wg, nwg, s_gemv);
    tile_flag_sync(d->bar_base, wg, nwg, nwg, sense, 4u, status);

    // 3+4. FUSED QkNormRopeKv + PagedKvStore across M * (q_heads + kv_heads) (DELETES PagedKvStore + tile_flag_sync(6)!)
    __shared__ float s_qk[1024];  // 4 waves x 256 floats (4 KiB), reused by FlashDecode+GatedNorm!
    {
        const uint32_t hd = d->head_dim;
        const uint32_t half = (d->rot_dim ? d->rot_dim : hd) >> 1;
        const uint32_t heads_tot = d->q_heads + d->kv_heads;
        const uint32_t tot = M * heads_tot;
        GPtr<const float> invf = as_gptr<const float>(d->inv_freq);
        GPtr<const uint32_t> pt = as_gptr<const uint32_t>(d->page_table);
        GPtr<uint16_t> kc = as_gptr<uint16_t>(d->k_cache);
        GPtr<uint16_t> vc = as_gptr<uint16_t>(d->v_cache);
        const __amdgpu_buffer_rsrc_t srd_vout = make_srd(d->v_out);
        float* sb = s_qk + wave * 256u;
        for (uint32_t base = wg * 4u; base < tot; base += nwg * 4u) {
            const uint32_t idx = base + wave;
            const bool active = (idx < tot);
            const uint32_t m = active ? (idx / heads_tot) : 0u;
            const uint32_t h = active ? (idx % heads_tot) : 0u;
            const bool is_q = (h < d->q_heads);
            const uint32_t lh = is_q ? h : (h - d->q_heads);
            const uint32_t stride = is_q ? q_rows : kv_dim;
            const __amdgpu_buffer_rsrc_t srd_v = make_srd(is_q ? d->qg_out : d->k_out);
            const uint32_t voff_e = m * stride + lh * hd;
            GPtr<float> v = active ? (as_gptr<float>(is_q ? d->qg_out : d->k_out) + voff_e) : nullptr;
            GPtr<const float> nw = active ? as_gptr<const float>(is_q ? d->q_nw : d->k_nw) : nullptr;
            if (active && hd <= 256u) {
                float ss = 0.0f;
                for (uint32_t i = lane; i < hd; i += 64u) {
                    const float x = mubuf_f32_glc(srd_v, (voff_e + i) << 2);
                    sb[i] = x;
                    ss = fmaf(x, x, ss);
                }
                if (nw) {
                    const float inv = vmm::rms_inv(wave_sum(ss), hd, d->eps);
                    for (uint32_t i = lane; i < hd; i += 64u) sb[i] = sb[i] * inv * nw[i];
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __syncthreads();
            if (active && hd <= 256u) {
                const uint32_t packed = (batch_seq && status) ? status[1u + m] : 0u;
                const uint32_t sid = batch_seq ? (packed >> 24) : 0u;
                const uint32_t pos = batch_seq ? (packed & 0x00ffffffu) : (pos0 + m);
                const float pos_f = batch_seq ? static_cast<float>(pos) : static_cast<float>(pos0 + tree_depth(tree_kind, m));
                const uint64_t kv_dst = is_q ? 0ull
                    : (batch_seq
                        ? ((static_cast<uint64_t>(sid) * d->page_tokens + pos) * kv_dim + static_cast<uint64_t>(lh) * hd)
                        : ((static_cast<uint64_t>(pt[pos / d->page_tokens]) * d->page_tokens + (pos % d->page_tokens)) * kv_dim + static_cast<uint64_t>(lh) * hd));
                for (uint32_t i = lane; i < half; i += 64u) {
                    float s, c;
                    __sincosf(pos_f * invf[i], &s, &c);
                    const float a = sb[i], b = sb[i + half];
                    const float ra = a * c - b * s, rb = b * c + a * s;
                    if (is_q) { v[i] = ra; v[i + half] = rb; }
                    else {
                        kc[kv_dst + i] = __half_as_ushort(__float2half_rn(ra));
                        kc[kv_dst + i + half] = __half_as_ushort(__float2half_rn(rb));
                    }
                }
                for (uint32_t i = 2u * half + lane; i < hd; i += 64u) {
                    if (is_q) { if (nw) v[i] = sb[i]; }
                    else kc[kv_dst + i] = __half_as_ushort(__float2half_rn(sb[i]));
                }
                if (!is_q) {
                    const uint32_t vo_base = m * kv_dim + lh * hd;
                    for (uint32_t i = lane; i < hd; i += 64u) {
                        vc[kv_dst + i] = __half_as_ushort(__float2half_rn(mubuf_f32_glc(srd_vout, (vo_base + i) << 2)));
                    }
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __syncthreads();
        }
    }
    tile_flag_sync(d->bar_base, wg, (M * (d->q_heads + d->kv_heads) + 3u) >> 2, nwg, sense, 5u, status);

    // 5+6. 16-Way Multi-WG (4 WGs x 4 waves) / 4-Wave Split-KV Causal FlashDecodeGqa + FUSED GatedNorm+Q8
    //   For pos0 >= 256 (when dead hc_attn.xn has room): 16 parallel KV splits/head -> 16x faster long-ctx!
    {
        __shared__ float s_mx[4];
        __shared__ float s_l[4];
        const uint32_t hd = __builtin_amdgcn_readfirstlane(d->head_dim);
        const uint32_t qh_n = __builtin_amdgcn_readfirstlane(d->q_heads);
        const uint32_t grp = __builtin_amdgcn_readfirstlane(d->gqa_group);
        const uint32_t q_off = __builtin_amdgcn_readfirstlane(d->q_head_off);
        const uint32_t pt_tok = __builtin_amdgcn_readfirstlane(d->page_tokens);
        const uint32_t nb_q = q_dim >> 5, nb_h = hd >> 5;
        const uint32_t tot = M * qh_n;
        const __amdgpu_buffer_rsrc_t srd_q = make_srd(d->qg_out);
        GPtr<const uint32_t> pt = as_gptr<const uint32_t>(d->page_table);
        GPtr<const uint16_t> kc = as_gptr<const uint16_t>(d->k_cache);
        GPtr<const uint16_t> vc = as_gptr<const uint16_t>(d->v_cache);
        auto* oq_g = reinterpret_cast<int8_t*>(d->oq);
        auto* os_g = reinterpret_cast<float*>(d->os);
        const uint32_t i4 = lane * 4u;
        const bool active_l = (i4 < hd);
        const bool split16 = (pos0 >= 256u) && (d->hc_attn.hc >= 4u) && (d->hc_attn.d >= 2048u) &&
                             (qh_n <= 7u) && (tot * 4u <= nwg) && (d->hc_attn.xn != 0ull);
        const uint32_t n_wgs_stage1 = split16 ? (tot * 4u) : tot;
        const uint32_t stride_t = split16 ? 16u : 4u;
        GPtr<float> scratch = split16 ? as_gptr<float>(d->hc_attn.xn) : nullptr;
        for (uint32_t widx = wg; widx < n_wgs_stage1; widx += nwg) {
            const uint32_t idx = split16 ? (widx >> 2) : widx;
            const uint32_t wg_sp = split16 ? (widx & 3u) : 0u;
            const uint32_t m = idx / qh_n;
            const uint32_t qh = idx % qh_n;
            const uint32_t kvh = (qh + q_off) / grp;
            const uint32_t packed = (batch_seq && status) ? status[1u + m] : 0u;
            const uint32_t sid = batch_seq ? (packed >> 24) : 0u;
            const uint32_t ctx = batch_seq ? ((packed & 0x00ffffffu) + 1u) : (pos0 + m + 1u);
            const uint32_t amask = tree_mask(tree_kind, m);
            const uint32_t q_base = m * q_rows + qh * hd;
            const float q0 = active_l ? mubuf_f32_glc(srd_q, (q_base + i4 + 0u) << 2) * d->scale : 0.0f;
            const float q1 = active_l ? mubuf_f32_glc(srd_q, (q_base + i4 + 1u) << 2) * d->scale : 0.0f;
            const float q2 = active_l ? mubuf_f32_glc(srd_q, (q_base + i4 + 2u) << 2) * d->scale : 0.0f;
            const float q3 = active_l ? mubuf_f32_glc(srd_q, (q_base + i4 + 3u) << 2) * d->scale : 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, mx = -1e30f, l = 0.0f;
            for (uint32_t t = wg_sp * 4u + wave; t < ctx; t += stride_t) {
                if (tree_kind != 0u && t >= pos0 && !((amask >> (t - pos0)) & 1u)) continue;
                const uint64_t b = batch_seq
                    ? ((static_cast<uint64_t>(sid) * pt_tok + t) * kv_dim + static_cast<uint64_t>(kvh) * hd)
                    : ((static_cast<uint64_t>(pt[t / pt_tok]) * pt_tok + (t % pt_tok)) * kv_dim + static_cast<uint64_t>(kvh) * hd);
                uint2 kv = make_uint2(0u, 0u), vv = make_uint2(0u, 0u);
                float s = 0.0f;
                if (active_l) {
                    asm volatile(
                        "global_load_dwordx2 %0, %2, off glc\n\t"
                        "global_load_dwordx2 %1, %3, off glc\n\t"
                        "s_waitcnt vmcnt(0)\n"
                        : "=&v"(kv), "=&v"(vv)
                        : "v"(&kc[b + i4]), "v"(&vc[b + i4])
                        : "memory");
                    const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
                    const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
                    s = fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, q3 * k23.y)));
                }
                s = wave_sum(s);
                const float nmx = fmaxf(mx, s);
                const float a = __expf(mx - nmx), bv = __expf(s - nmx);
                l = l * a + bv;
                if (active_l) {
                    const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
                    const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
                    o0 = fmaf(bv, v01.x, o0 * a);
                    o1 = fmaf(bv, v01.y, o1 * a);
                    o2 = fmaf(bv, v23.x, o2 * a);
                    o3 = fmaf(bv, v23.y, o3 * a);
                }
                mx = nmx;
            }
            if (lane == 0u) { s_mx[wave] = mx; s_l[wave] = l; }
            if (active_l) {
                float* sw = s_qk + wave * 256u;
                sw[i4 + 0u] = o0; sw[i4 + 1u] = o1; sw[i4 + 2u] = o2; sw[i4 + 3u] = o3;
            }
            __syncthreads();
            if (wave == 0u) {
                const float gm = fmaxf(fmaxf(s_mx[0], s_mx[1]), fmaxf(s_mx[2], s_mx[3]));
                const float w0 = (s_l[0] > 0.0f) ? __expf(s_mx[0] - gm) : 0.0f;
                const float w1 = (s_l[1] > 0.0f) ? __expf(s_mx[1] - gm) : 0.0f;
                const float w2 = (s_l[2] > 0.0f) ? __expf(s_mx[2] - gm) : 0.0f;
                const float w3 = (s_l[3] > 0.0f) ? __expf(s_mx[3] - gm) : 0.0f;
                const float gl = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
                if (split16) {
                    GPtr<float> sp_out = scratch + static_cast<uint64_t>(widx) * 260u;
                    if (active_l) {
                        sp_out[i4 + 0u] = s_qk[0u + i4 + 0u] * w0 + s_qk[256u + i4 + 0u] * w1 + s_qk[512u + i4 + 0u] * w2 + s_qk[768u + i4 + 0u] * w3;
                        sp_out[i4 + 1u] = s_qk[0u + i4 + 1u] * w0 + s_qk[256u + i4 + 1u] * w1 + s_qk[512u + i4 + 1u] * w2 + s_qk[768u + i4 + 1u] * w3;
                        sp_out[i4 + 2u] = s_qk[0u + i4 + 2u] * w0 + s_qk[256u + i4 + 2u] * w1 + s_qk[512u + i4 + 2u] * w2 + s_qk[768u + i4 + 2u] * w3;
                        sp_out[i4 + 3u] = s_qk[0u + i4 + 3u] * w0 + s_qk[256u + i4 + 3u] * w1 + s_qk[512u + i4 + 3u] * w2 + s_qk[768u + i4 + 3u] * w3;
                    }
                    if (lane == 0u) { sp_out[256u] = gm; sp_out[257u] = gl; }
                } else {
                    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                    if (active_l) {
                        float y0 = (s_qk[0u + i4 + 0u] * w0 + s_qk[256u + i4 + 0u] * w1 + s_qk[512u + i4 + 0u] * w2 + s_qk[768u + i4 + 0u] * w3) * inv_l;
                        float y1 = (s_qk[0u + i4 + 1u] * w0 + s_qk[256u + i4 + 1u] * w1 + s_qk[512u + i4 + 1u] * w2 + s_qk[768u + i4 + 1u] * w3) * inv_l;
                        float y2 = (s_qk[0u + i4 + 2u] * w0 + s_qk[256u + i4 + 2u] * w1 + s_qk[512u + i4 + 2u] * w2 + s_qk[768u + i4 + 2u] * w3) * inv_l;
                        float y3 = (s_qk[0u + i4 + 3u] * w0 + s_qk[256u + i4 + 3u] * w1 + s_qk[512u + i4 + 3u] * w2 + s_qk[768u + i4 + 3u] * w3) * inv_l;
                        if (d->gated_q) {
                            const uint32_t g_base = m * q_rows + q_dim + qh * hd + i4;
                            const float4 gv = mubuf_f32x4_glc(srd_q, g_base << 2);
                            y0 *= 1.0f / (1.0f + __expf(-gv.x));
                            y1 *= 1.0f / (1.0f + __expf(-gv.y));
                            y2 *= 1.0f / (1.0f + __expf(-gv.z));
                            y3 *= 1.0f / (1.0f + __expf(-gv.w));
                        }
                        s_qk[i4 + 0u] = y0; s_qk[i4 + 1u] = y1; s_qk[i4 + 2u] = y2; s_qk[i4 + 3u] = y3;
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    __builtin_amdgcn_wave_barrier();
                    const uint32_t hsub = lane & 31u, hw2 = lane >> 5;
                    for (uint32_t bh = hw2; bh < nb_h; bh += 2u) {
                        const uint32_t ch = bh * 32u + hsub;
                        const uint32_t gc = qh * hd + ch;
                        quant_q8_32(gc >> 5, gc, q_dim, s_qk[ch], oq_g + static_cast<uint64_t>(m) * q_dim, os_g + static_cast<uint64_t>(m) * nb_q, hsub);
                    }
                }
            }
            __syncthreads();
        }
        if (split16) {
            tile_flag_sync(d->bar_base, wg, n_wgs_stage1, nwg, sense, 6u, status);
            if (wg < tot && wave == 0u) {
                const uint32_t idx = wg;
                const uint32_t m = idx / qh_n, qh = idx % qh_n;
                const __amdgpu_buffer_rsrc_t srd_sc = make_srd(d->hc_attn.xn);
                const uint32_t b0 = (idx * 4u + 0u) * 260u, b1 = (idx * 4u + 1u) * 260u;
                const uint32_t b2 = (idx * 4u + 2u) * 260u, b3 = (idx * 4u + 3u) * 260u;
                const float m0 = mubuf_f32_glc(srd_sc, (b0 + 256u) << 2), l0 = mubuf_f32_glc(srd_sc, (b0 + 257u) << 2);
                const float m1 = mubuf_f32_glc(srd_sc, (b1 + 256u) << 2), l1 = mubuf_f32_glc(srd_sc, (b1 + 257u) << 2);
                const float m2 = mubuf_f32_glc(srd_sc, (b2 + 256u) << 2), l2 = mubuf_f32_glc(srd_sc, (b2 + 257u) << 2);
                const float m3 = mubuf_f32_glc(srd_sc, (b3 + 256u) << 2), l3 = mubuf_f32_glc(srd_sc, (b3 + 257u) << 2);
                const float gm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
                const float w0 = (l0 > 0.0f) ? __expf(m0 - gm) : 0.0f;
                const float w1 = (l1 > 0.0f) ? __expf(m1 - gm) : 0.0f;
                const float w2 = (l2 > 0.0f) ? __expf(m2 - gm) : 0.0f;
                const float w3 = (l3 > 0.0f) ? __expf(m3 - gm) : 0.0f;
                const float gl = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;
                const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                if (active_l) {
                    const float4 p0 = mubuf_f32x4_glc(srd_sc, (b0 + i4) << 2);
                    const float4 p1 = mubuf_f32x4_glc(srd_sc, (b1 + i4) << 2);
                    const float4 p2 = mubuf_f32x4_glc(srd_sc, (b2 + i4) << 2);
                    const float4 p3 = mubuf_f32x4_glc(srd_sc, (b3 + i4) << 2);
                    float y0 = (p0.x * w0 + p1.x * w1 + p2.x * w2 + p3.x * w3) * inv_l;
                    float y1 = (p0.y * w0 + p1.y * w1 + p2.y * w2 + p3.y * w3) * inv_l;
                    float y2 = (p0.z * w0 + p1.z * w1 + p2.z * w2 + p3.z * w3) * inv_l;
                    float y3 = (p0.w * w0 + p1.w * w1 + p2.w * w2 + p3.w * w3) * inv_l;
                    if (d->gated_q) {
                        const uint32_t g_base = m * q_rows + q_dim + qh * hd + i4;
                        const float4 gv = mubuf_f32x4_glc(srd_q, g_base << 2);
                        y0 *= 1.0f / (1.0f + __expf(-gv.x));
                        y1 *= 1.0f / (1.0f + __expf(-gv.y));
                        y2 *= 1.0f / (1.0f + __expf(-gv.z));
                        y3 *= 1.0f / (1.0f + __expf(-gv.w));
                    }
                    s_qk[i4 + 0u] = y0; s_qk[i4 + 1u] = y1; s_qk[i4 + 2u] = y2; s_qk[i4 + 3u] = y3;
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                __builtin_amdgcn_wave_barrier();
                const uint32_t hsub = lane & 31u, hw2 = lane >> 5;
                for (uint32_t bh = hw2; bh < nb_h; bh += 2u) {
                    const uint32_t ch = bh * 32u + hsub;
                    const uint32_t gc = qh * hd + ch;
                    quant_q8_32(gc >> 5, gc, q_dim, s_qk[ch], oq_g + static_cast<uint64_t>(m) * q_dim, os_g + static_cast<uint64_t>(m) * nb_q, hsub);
                }
            }
        }
    }
    tile_flag_sync(d->bar_base, wg, M * d->q_heads, nwg, sense, 7u, status);

    // 7+8+9. Weight-once LDS-cached attn_output GEMV (2x block prefetch) + Fused 4-Wave AR/HcPost/8-seg SS!
    gemv_q8_verify_lds<4u>(d_va, M, wg, nwg, s_gemv);
    tile_flag_sync(d->bar_base, wg, nwg, nwg, sense, 9u, status);

    const uint32_t ss_mode = (d->hc_ffn.hc > 1u && d->hc_attn.d == 2048u && M * d->hc_attn.hc <= 48u) ? 1u : 0u;
    const uint64_t ss_va = ss_mode ? (d->bar_base + 10ull * 128ull) : 0ull;
    const uint64_t inj_va = d->hc_attn.li + static_cast<uint64_t>(d->hc_attn.hc_rank) * 4ull;
    const uint32_t hc_li = ((d->hc_attn.hc_rank + d->hc_attn.hc) << 8) | d->hc_attn.hc;
    const uint32_t cols_M = (d->hc_attn.d << 8) | M;
    bool need_hc = (d->ar_desc == 0ull);
    if (!need_hc) {
        const uint32_t rc = ar_tile_hcpost_ss_verify_m(d->ar_desc, d->hc_buf, inj_va, d->bar_base, hc_li, cols_M,
                10u | 0x10u | (ss_mode << 6), sense, status);
        if (rc == 0u) return;
        need_hc = (rc == 2u);
    }
    if (need_hc) {
        hc_post_ss_verify_m(d->hc_buf, d->mo, inj_va, ss_va, hc_li, cols_M, wg, nwg);
        tile_flag_sync(d->bar_base, wg, ss_va ? (M * d->hc_attn.hc * 8u) : nwg, nwg, sense, 11u, status);
    }

    // 10. 240-WG HC FFN Pre-Mix -> F32 d->fcur ONLY (phases 12, 13)
    if (d->hc_ffn.hc > 1u) {
        hc_pre_verify(d->hc_ffn, d->hc_buf, d->eps, d->fcur, 0ull, 0ull,
                      d->bar_base, 12u, M, sense, wg, nwg, tid, status, false, true, ss_va);
    }
    VJ_VPROF_BAR(&d->bar_base, 15u, wg, tid);
}

// ============================================================================
// Straight-Line M-Token PLE Verify Kernel (M = 1..12, 240 WGs)
//   Dispatched immediately before vj_vm_gdn_verify_straight on layers with PLE,
//   eliminating the slow ~358 us bytecode interpreter fallback in verify_batch.
//   Supports full LumoTree snapshots, tree topologies (tk), and batch slot_mode.
// ============================================================================
namespace {
__device__ __forceinline__ void ple_gemv_8r_verify(
    uint64_t w_va, uint64_t wd_va, uint64_t x_va, uint64_t xd_va, uint64_t y_va,
    uint32_t rows, uint32_t cols, uint32_t M, uint32_t wg, uint32_t nwg, uint32_t tid) {
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t ns = (cols + 31u) >> 5, n16 = cols >> 4;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
    const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(wd_va);
    GPtr<float> y = as_gptr<float>(y_va);
    for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
        GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(r) * ns;
#if VJ_DENSE_W4
        const uint32_t roff = r * (cols >> 1);
#else
        const uint32_t roff = r * cols;
#endif
        for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
            const uint32_t bm = (M - m0 < 4u) ? (M - m0) : 4u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#if VJ_DENSE_W4
            for (uint32_t b = sub; b < ns; b += 32u) {
                const uint4 uw = xor8_w4(mubuf_x4_nt(srd_w, roff + (b << 4)));
                const float ws = f16(wdr[b]);
                for (uint32_t dm = 0u; dm < bm; ++dm) {
                    const uint32_t m = m0 + dm;
                    int32_t sx = 0, dp = 0;
                    #pragma nounroll
                    for (uint32_t k = 0u; k < 2u; ++k) {
                        const uint4 xp = mubuf_x4_cached(srd_x, m * cols + (b << 5) + (k << 4));
                        sx = dot4(0x01010101u, xp.x, sx); sx = dot4(0x01010101u, xp.y, sx);
                        sx = dot4(0x01010101u, xp.z, sx); sx = dot4(0x01010101u, xp.w, sx);
                        const uint32_t ua = k ? uw.z : uw.x, ub = k ? uw.w : uw.y;
                        dp = dot4(ua & 0x0F0F0F0Fu, xp.x, dp);
                        dp = dot4((ua >> 4) & 0x0F0F0F0Fu, xp.y, dp);
                        dp = dot4(ub & 0x0F0F0F0Fu, xp.z, dp);
                        dp = dot4((ub >> 4) & 0x0F0F0F0Fu, xp.w, dp);
                    }
                    const float xs = mubuf_f32_cached(srd_xd, (m * ns + b) << 2);
                    const float p = static_cast<float>(dp - (sx << 3)) * (ws * xs);
                    if (dm == 0u) a0 += p; else if (dm == 1u) a1 += p; else if (dm == 2u) a2 += p; else a3 += p;
                }
            }
#else
            for (uint32_t t = sub; t < n16; t += 32u) {
                const uint4 wv = mubuf_x4_nt(srd_w, roff + (t << 4));
                const uint32_t b = t >> 1;
                const float ws = f16(wdr[b]);
                for (uint32_t dm = 0u; dm < bm; ++dm) {
                    const uint32_t m = m0 + dm;
                    const uint4 xv = mubuf_x4_cached(srd_x, m * cols + (t << 4));
                    const float xs = mubuf_f32_cached(srd_xd, (m * ns + b) << 2);
                    int32_t dp = dot4(wv.x, xv.x); dp = dot4(wv.y, xv.y, dp); dp = dot4(wv.z, xv.z, dp); dp = dot4(wv.w, xv.w, dp);
                    const float p = static_cast<float>(dp) * (ws * xs);
                    if (dm == 0u) a0 += p; else if (dm == 1u) a1 += p; else if (dm == 2u) a2 += p; else a3 += p;
                }
            }
#endif
            for (uint32_t dm = 0u; dm < bm; ++dm) {
                float a = (dm == 0u) ? a0 : (dm == 1u) ? a1 : (dm == 2u) ? a2 : a3;
                a += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(a), 0xB1, 0xF, 0xF, true));
                a += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(a), 0x4E, 0xF, 0xF, true));
                a += swz32<0x101F>(a);
                a += swz32<0x201F>(a);
                a += swz32<0x401F>(a);
                if (sub == 0u) y[static_cast<uint64_t>(m0 + dm) * rows + r] = a;
            }
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(kThreads, 4)
void vj_vm_ple_verify_straight(const PleVerifyDesc* __restrict__ d,
                               uint32_t M,
                               uint32_t cfg_sense,
                               uint32_t* __restrict__ status) {
    const uint32_t sense = cfg_sense & 0x07ffffffu;
    const uint32_t tk = (cfg_sense >> 28) & 3u;
    const bool save_snaps = (cfg_sense & 0x80000000u) != 0u;
    const bool slot_mode = (cfg_sense & 0x08000000u) != 0u;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    asm volatile("buffer_wbinvl1" ::: "memory");

    // 1. Quantize pe_in[M, pe_dim] -> pe_q, pe_s
    const uint32_t nb_p = d->pe_dim >> 5;
    const uint32_t tot_blk = M * nb_p;
    const auto* pe = reinterpret_cast<const float*>(d->pe_in);
    auto* pq = reinterpret_cast<int8_t*>(d->pe_q);
    auto* ps = reinterpret_cast<float*>(d->pe_s);
    for (uint32_t bi = wg * 8u + hw; bi < tot_blk; bi += nwg * 8u) {
        const uint32_t m = bi / nb_p, b = bi % nb_p, c = b * 32u + sub;
        const float v = (c < d->pe_dim) ? pe[static_cast<uint64_t>(m) * d->pe_dim + c] : 0.0f;
#if VJ_DENSE_W4
        quant_q8_32_w4(b, c, d->pe_dim, v, pq + static_cast<uint64_t>(m) * d->pe_dim, ps + static_cast<uint64_t>(m) * nb_p, sub);
#else
        quant_q8_32(b, c, d->pe_dim, v, pq + static_cast<uint64_t>(m) * d->pe_dim, ps + static_cast<uint64_t>(m) * nb_p, sub);
#endif
    }
    tile_flag_sync(d->bar_base, wg, (tot_blk + 7u) >> 3, nwg, sense, 0u, status);

    // 2. Weight-once 8-row/WG GEMVs for ple_key [hc*d, pe_dim] and ple_val [d, pe_dim]
    asm volatile("buffer_wbinvl1" ::: "memory");
    const uint32_t hc = d->hc, dm = d->d, hcd = hc * dm;
    ple_gemv_8r_verify(d->ple_kw, d->ple_ks, d->pe_q, d->pe_s, d->ple_pk, hcd, d->pe_dim, M, wg, nwg, tid);
    ple_gemv_8r_verify(d->ple_vw, d->ple_vs, d->pe_q, d->pe_s, d->ple_pv, dm, d->pe_dim, M, wg, nwg, tid);
    tile_flag_sync(d->bar_base, wg, nwg, nwg, sense, 1u, status);

    // 3. Fused PleGate + HcNorm over M * hc rows
    {
        __shared__ float s_red[16];
        const __amdgpu_buffer_rsrc_t srd_pk = make_srd(d->ple_pk);
        const __amdgpu_buffer_rsrc_t srd_pv = make_srd(d->ple_pv);
        const auto* hc_in = reinterpret_cast<const float*>(d->hc_buf);
        const auto* nw = reinterpret_cast<const float*>(d->ple_nw);
        const auto* cnw = reinterpret_cast<const float*>(d->ple_cnw);
        auto* pg = reinterpret_cast<float*>(d->ple_pg);
        auto* pn = reinterpret_cast<float*>(d->ple_pn);
        const uint32_t tot = M * hc;
        for (uint32_t idx = wg; idx < tot; idx += nwg) {
            const uint32_t m = idx / hc, s = idx % hc;
            float kk = 0.0f, qq = 0.0f, qk = 0.0f;
            for (uint32_t i = tid; i < dm; i += kThreads) {
                const float kv = mubuf_f32_glc(srd_pk, (idx * dm + i) << 2);
                const float qv = hc_in[static_cast<uint64_t>(idx) * dm + i];
                kk = fmaf(kv, kv, kk);
                qq = fmaf(qv, qv, qq);
                qk = fmaf(kv * nw[s * dm + i], qv * nw[(hc + s) * dm + i], qk);
            }
            kk = wave_sum(kk); qq = wave_sum(qq); qk = wave_sum(qk);
            if (lane == 0u) { s_red[wave] = kk; s_red[4u + wave] = qq; s_red[8u + wave] = qk; }
            __syncthreads();
            const float ik = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(dm) + d->eps);
            const float iq = rsqrtf((s_red[4] + s_red[5] + s_red[6] + s_red[7]) / static_cast<float>(dm) + d->eps);
            const float gate = vmm::ple_gate((s_red[8] + s_red[9] + s_red[10] + s_red[11]) * ik * iq, dm);
            __syncthreads();
            float ss = 0.0f;
            for (uint32_t i = tid; i < dm; i += kThreads) {
                const float gv = mubuf_f32_glc(srd_pv, (m * dm + i) << 2) * gate;
                pg[static_cast<uint64_t>(idx) * dm + i] = gv;
                ss = fmaf(gv, gv, ss);
            }
            ss = wave_sum(ss);
            if (lane == 0u) s_red[12u + wave] = ss;
            __syncthreads();
            const float inv_c = rsqrtf((s_red[12] + s_red[13] + s_red[14] + s_red[15]) / static_cast<float>(dm) + d->eps);
            for (uint32_t i = tid; i < dm; i += kThreads) {
                const float gv = pg[static_cast<uint64_t>(idx) * dm + i];
                pn[static_cast<uint64_t>(idx) * dm + i] = gv * inv_c * cnw[s * dm + i];
            }
            __syncthreads();
        }
        tile_flag_sync(d->bar_base, wg, tot, nwg, sense, 2u, status);
    }

    // 4. PleConv (with full LumoTree snapshot & continuous-batch slot_mode support)
    {
        const __amdgpu_buffer_rsrc_t srd_pn = make_srd(d->ple_pn);
        const __amdgpu_buffer_rsrc_t srd_pg = make_srd(d->ple_pg);
        const auto* w = reinterpret_cast<const float*>(d->ple_cw);
        auto* hist = reinterpret_cast<float*>(d->ple_hist);
        auto* hid_all = reinterpret_cast<float*>(d->hc_buf);
        auto* snap = (save_snaps || tk != 0u) ? reinterpret_cast<float*>(d->ple_snap) : nullptr;
        const uint32_t K = d->ple_k, dil = d->ple_dil ? d->ple_dil : 1u;
        const uint32_t hist_len = (K - 1u) * dil;
        const uint64_t hist_floats = static_cast<uint64_t>(hcd) * hist_len;
        for (uint32_t c = wg * kThreads + tid; c < hcd; c += nwg * kThreads) {
            const float* wc = w + static_cast<uint64_t>(c) * K;
            float* hc0 = hist + static_cast<uint64_t>(c) * hist_len;
            for (uint32_t m = 0u; m < M; ++m) {
                float* hptr = slot_mode ? (hc0 + static_cast<uint64_t>(status[1u + m] >> 24) * hist_floats) : hc0;
                const uint32_t par = tree_parent(tk, m);
                const float* src = (tk != 0u && snap && m > 0u && hist_len > 0u && par != m - 1u)
                                       ? (snap + static_cast<uint64_t>(par) * hist_floats + static_cast<uint64_t>(c) * hist_len)
                                       : hptr;
                const float x = mubuf_f32_glc(srd_pn, (m * hcd + c) << 2);
                float acc = x * wc[K - 1u];
                for (uint32_t k = 0u; k + 1u < K; ++k) acc = fmaf(src[k * dil], wc[k], acc);
                if (hist_len > 0u) {
                    for (uint32_t h = 0u; h + 1u < hist_len; ++h) hptr[h] = src[h + 1u];
                    hptr[hist_len - 1u] = x;
                }
                const float silu = acc / (1.0f + __expf(-acc));
                hid_all[static_cast<uint64_t>(m) * hcd + c] +=
                    mubuf_f32_glc(srd_pg, (m * hcd + c) << 2) + silu;
                if (snap && (m + 1u) < M && m < 11u && hist_len > 0u) {
                    float* sn = snap + static_cast<uint64_t>(m) * hist_floats + static_cast<uint64_t>(c) * hist_len;
                    for (uint32_t h = 0u; h < hist_len; ++h) sn[h] = hptr[h];
                }
            }
        }
    }
}
