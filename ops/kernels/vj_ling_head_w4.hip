// SPDX-License-Identifier: AGPL-3.0-only
// Task 09 standalone straight-line Ling LM head (<=40 VGPR, 0 flat_ops, 0 scratch).
// Exports vj_ling_head_straight_q8 (Q8_0 fast-order head, bit-exact with bytecode gemv_q8)
// and vj_ling_head_straight_w4 (opt-in VJ_Q4_DOT8 head). Single launch: fused
// final_rmsnorm(x + res) -> Q8_1 in LDS -> DP4A GEMV -> WG argmax -> 8-byte BAR0 tropical argmax.
#define VJ_HEAD_LM_W4 1
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "ops/kernels/vj_vm_straight_desc.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_math.hpp"
#include "ops/kernels/vj_vm_router.hpp"
#include "ops/kernels/vj_vm_ar.hpp"
#include "ops/kernels/vj_ling_straight_abi.hpp"
// SPDX-License-Identifier: AGPL-3.0-only
// Straight-line persistent gfx906 block super-kernels (vj_vm_gdn_straight, vj_vm_gqa_straight, vj_vm_moe_straight).
// Zero bytecode interpreter, zero mid-block buffer_wbinvl1 wipes (glc=1 coherent handoffs),
// 4-SGPR MUBUF dwordx4 weight streaming (LDS=0), fused HC (HcPost+HcNorm+Q8, hc_up+HcReduce+Q8/Sub4),
// and zero-HBM2-intermediate fused MoE (Gate+Up->SiLU*Up->Sub4 and Down+ShDown+Combine in registers).

namespace {
using namespace vegajet::vm;
namespace vmm = vegajet::vmmath;
constexpr uint32_t kThreads = 256;

__device__ __forceinline__ float f16(uint16_t x) { return __half2float(__ushort_as_half(x)); }
__device__ __forceinline__ int32_t dot4(uint32_t a, uint32_t b, int32_t c = 0) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ int32_t dot8(uint32_t a, uint32_t b, int32_t c = 0) {
    return __builtin_amdgcn_sdot8(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ uint32_t s4x4_to_s8x4(uint32_t nib4) {
    const uint32_t lo = nib4 & 0x0F0F0F0Fu;
    const uint32_t s = lo & 0x08080808u;
    return lo | ((s << 1) | (s << 2) | (s << 3) | (s << 4));
}
__device__ __forceinline__ uint4 perm_x16_for_w4(uint4 x) {
    return make_uint4(
        __builtin_amdgcn_perm(x.y, x.x, 0x06040200u),
        __builtin_amdgcn_perm(x.y, x.x, 0x07050301u),
        __builtin_amdgcn_perm(x.w, x.z, 0x06040200u),
        __builtin_amdgcn_perm(x.w, x.z, 0x07050301u));
}
__device__ __forceinline__ int32_t dot32_w4_a8(uint4 wv, uint4 xa, uint4 xb) {
    int32_t dp = dot4(s4x4_to_s8x4(wv.x), xa.x);
    dp = dot4(s4x4_to_s8x4(wv.x >> 4), xa.y, dp);
    dp = dot4(s4x4_to_s8x4(wv.y), xa.z, dp);
    dp = dot4(s4x4_to_s8x4(wv.y >> 4), xa.w, dp);
    dp = dot4(s4x4_to_s8x4(wv.z), xb.x, dp);
    dp = dot4(s4x4_to_s8x4(wv.z >> 4), xb.y, dp);
    dp = dot4(s4x4_to_s8x4(wv.w), xb.z, dp);
    dp = dot4(s4x4_to_s8x4(wv.w >> 4), xb.w, dp);
    return dp;
}
// Bit-exact XOR-8 twin of dot32_w4_a8: every signed nibble n is mapped to the unsigned
// int8 (n + 8) by w ^ 0x88888888, so the 32-weight dot needs only AND/SHR + v_dot4
// (no 64-bit shift/OR sign-extension mads).  The caller subtracts 8*sum(x[0..31]) once
// per block (s_xs[b]).  Same operand order and same permuted x layout as dot32_w4_a8.
__device__ __forceinline__ int32_t dot32_w4_xor(uint4 wv, uint4 xa, uint4 xb) {
    const uint32_t m = 0x0F0F0F0Fu;
    uint32_t u = wv.x ^ 0x88888888u;
    int32_t d = dot4(u & m, xa.x);
    d = dot4((u >> 4) & m, xa.y, d);
    u = wv.y ^ 0x88888888u;
    d = dot4(u & m, xa.z, d);
    d = dot4((u >> 4) & m, xa.w, d);
    u = wv.z ^ 0x88888888u;
    d = dot4(u & m, xb.x, d);
    d = dot4((u >> 4) & m, xb.y, d);
    u = wv.w ^ 0x88888888u;
    d = dot4(u & m, xb.z, d);
    return dot4((u >> 4) & m, xb.w, d);
}
// LDS staging layout for the head GEMV.  Block b's 32 int8 activations are split into two
// SoA 16-byte chunks so a 32-lane half-wave reads stride-16 B (conflict-free ds_read_b128)
// instead of stride-32 B.  The 32-byte pad places chunk B at bank offset 8, which also makes
// the quantization stores conflict-free across the two half-waves of a wave64.
struct alignas(16) HeadXStage {
    uint4 a[128];
    uint8_t pad_[32];
    uint4 b[128];
};
static_assert(offsetof(HeadXStage, b) == 2080u, "HeadXStage bank-offset layout");
#define VJ_TOP2_ADD(a, r, bv, bv2, bi, bi2) do { \
    const float _a = (a); const uint32_t _r = (r); \
    if (_a > (bv) || (_a == (bv) && _r < (bi))) { (bv2) = (bv); (bi2) = (bi); (bv) = _a; (bi) = _r; } \
    else if (_a > (bv2) || (_a == (bv2) && _r < (bi2))) { (bv2) = _a; (bi2) = _r; } \
} while (0)
// hw is 0..7 and unit is uniform; bitmask sums avoid v_mul_lo_u32 (0 MUL32 gate).
__device__ __forceinline__ uint32_t hw_scale8(uint32_t hw, uint32_t unit) {
    const uint32_t m1 = 0u - (hw & 1u);
    const uint32_t m2 = 0u - ((hw >> 1) & 1u);
    const uint32_t m4 = 0u - ((hw >> 2) & 1u);
    return (m1 & unit) + (m2 & (unit << 1)) + (m4 & (unit << 2));
}
template <int P> __device__ __forceinline__ float swz32(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), P));
}
template <int P> __device__ __forceinline__ uint32_t swz32u(uint32_t x) {
    return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(x), P));
}
// Explicit cross-half-wave exchange with a freshly supplied lane id so the compiler
// does not keep a ds_bpermute address vector live across the whole GEMV loop.
__device__ __forceinline__ float shfl_xor32_f(float x, uint32_t lane) {
    return __int_as_float(__builtin_amdgcn_ds_bpermute(static_cast<int>((lane ^ 32u) << 2), __float_as_int(x)));
}
__device__ __forceinline__ uint32_t shfl_xor32_u(uint32_t x, uint32_t lane) {
    return static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((lane ^ 32u) << 2), static_cast<int>(x)));
}
#define VJ_ARGMAX_MERGE(TV, TV2, TI, TI2, OV1, OV2, OI1, OI2) do { \
    const float _ov1 = (OV1), _ov2 = (OV2); \
    const uint32_t _oi1 = (OI1), _oi2 = (OI2); \
    if (_oi1 != 0xffffffffu) { \
        if (_ov1 > (TV) || (_ov1 == (TV) && _oi1 < (TI))) { (TV2) = (TV); (TI2) = (TI); (TV) = _ov1; (TI) = _oi1; } \
        else if (_oi1 != (TI) && (_ov1 > (TV2) || (_ov1 == (TV2) && _oi1 < (TI2)))) { (TV2) = _ov1; (TI2) = _oi1; } \
    } \
    if (_oi2 != 0xffffffffu && _oi2 != (TI) && (_ov2 > (TV2) || (_ov2 == (TV2) && _oi2 < (TI2)))) { (TV2) = _ov2; (TI2) = _oi2; } \
} while (0)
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

// 4-SGPR MUBUF SRD (untyped 32-bit offset, glc=1 slc=1 nontemporal streaming, LDS=0)
__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_srd(uint64_t va) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    const uint64_t u = (static_cast<uint64_t>(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF, 0x00027000);
}
__device__ __forceinline__ uint4 mubuf_x4_nt(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, 3));
}
__device__ __forceinline__ uint4 mubuf_x4_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, 1));
}
__device__ __forceinline__ uint2 mubuf_x2_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(rsrc, voff, soff, 1));
}
__device__ __forceinline__ uint32_t mubuf_u32_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc, voff, soff, 1);
}
__device__ __forceinline__ float mubuf_f32_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rsrc, voff, soff, 1));
}
__device__ __forceinline__ float4 mubuf_f32x4_glc(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, 1));
}
__device__ __forceinline__ float4 mubuf_f32x4_nt(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, 3));
}
__device__ __forceinline__ uint32_t mubuf_u16(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff = 0u) {
    return __builtin_amdgcn_raw_buffer_load_b16(rsrc, voff, soff, 0);
}
__device__ __forceinline__ uint32_t fresh_tid() {
    uint32_t t = threadIdx.x;
    asm volatile("" : "+v"(t));
    return t;
}

template <typename T>
using GPtr = T __attribute__((address_space(1)))*;

template <typename T>
__device__ __forceinline__ GPtr<T> as_gptr(uint64_t va) {
    return reinterpret_cast<GPtr<T>>(va);
}

__device__ __forceinline__ float ld_f32_glc(const float* p) {
    float v;
    asm volatile("global_load_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ float ld_f32_glc_pipe(GPtr<const float> p) {
    float v;
    asm volatile("global_load_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ float4 ld_f32x4_glc_pipe(GPtr<const float4> p) {
    float4 v;
    asm volatile("global_load_dwordx4 %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint2 ld_u32x2_glc_pipe(GPtr<const uint2> p) {
    uint2 v;
    asm volatile("global_load_dwordx2 %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_u32_glc(GPtr<const uint32_t> p) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint16_t ld_u16_glc(GPtr<const uint16_t> p) {
    uint32_t v;
    asm volatile("global_load_ushort %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return static_cast<uint16_t>(v);
}

// L2-coherent grid barrier leaf (noinline leaf -> 0 B spill, saves ~3 KB .text per super-kernel!)
static __device__ __forceinline__ void bar_glc_leaf(uint64_t bar_base, uint32_t slot, uint32_t n_wgs, uint32_t sense, uint32_t* status) {
    GPtr<uint32_t> bar = as_gptr<uint32_t>(bar_base + static_cast<uint64_t>(slot) * 128ull);
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t arrived = __atomic_fetch_add(&bar[0], 1u, __ATOMIC_RELAXED) + 1u;
        if (arrived == n_wgs) {
            __atomic_store_n(&bar[0], 0u, __ATOMIC_RELAXED);
            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            __atomic_store_n(&bar[16], sense, __ATOMIC_RELEASE);
        } else {
            bool done = false;
            const uint64_t t0 = vegajet::vmar::ar_clock();
            #pragma nounroll
            for (uint32_t spin = 0u;; ++spin) {
                if (ld_u32_glc(&bar[16]) == sense) { done = true; break; }
                if (vegajet::vmar::ar_clock() - t0 >= kSpinTimeoutTicks || vegajet::vmar::ar_spin_abort(status, spin)) break;
                __builtin_amdgcn_s_sleep(1);
            }
            if (!done) vegajet::vmar::ar_note_timeout(status, vegajet::vmar::kSiteBarGlc, slot, sense, ld_u32_glc(&bar[16]));
        }
    }
    __syncthreads();
}
__device__ __forceinline__ bool bar_glc(uint64_t bar_base, uint32_t slot, uint32_t n_wgs, uint32_t sense, uint32_t* status) {
    bar_glc_leaf(bar_base, slot, n_wgs, sense, status);
    return true;
}

// (bar_glc_subset permanently retired — full bar_glc is 100% race-free and faster!)

// Tile-local producer-consumer flags in sbar_va slots 2..9 (bar_base + 256..1279 = 256 uint32_t entries).
// L2-coherent glc=1, slc=0 (intra-GPU across 60 CUs sharing L2; zero HBM2 bypass or __threadfence/wbinvl1 overhead).
__device__ __forceinline__ void st_u32_glc(GPtr<uint32_t> p, uint32_t v) {
    asm volatile("global_store_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" :: "v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ void st_f32_glc(GPtr<float> p, float v) {
    asm volatile("global_store_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" :: "v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ uint32_t tile_flag_tag(uint32_t tok_ep, uint32_t phase) {
    return (tok_ep << 4) | (phase & 0xFu);
}
__device__ __forceinline__ void tile_flag_post(uint64_t bar_base, uint32_t wg, uint32_t tag) {
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0u) {
        st_u32_glc(as_gptr<uint32_t>(bar_base) + 64u + wg, tag);
    }
}
__device__ __forceinline__ bool tile_flag_wait(GPtr<const uint32_t> flag_ptr, uint32_t expected_tag,
                                               uint32_t* status, bool inv_l1 = false) {
    __shared__ uint32_t s_to;
    if (threadIdx.x == 0u) {
        s_to = 0u;
        bool done = false;
        const uint64_t t0 = vegajet::vmar::ar_clock();
        #pragma nounroll
        for (uint32_t spin = 0u;; ++spin) {
            if (static_cast<int32_t>(ld_u32_glc(flag_ptr) - expected_tag) >= 0) { done = true; break; }
            if (vegajet::vmar::ar_clock() - t0 >= kSpinTimeoutTicks || vegajet::vmar::ar_spin_abort(status, spin)) break;
            __builtin_amdgcn_s_sleep(1);
        }
        if (!done) {
            s_to = 1u;
            if (status) atomicOr(status, 2u);  // intra-GPU flag: bounded + sticky, no forensics (.text budget)
        }
    }
    __syncthreads();
    if (s_to != 0u) return false;
    if (inv_l1) asm volatile("buffer_wbinvl1" ::: "memory");
    return true;
}
__device__ __forceinline__ uint32_t mod_nwg(uint32_t x, uint32_t nwg) {
    #pragma nounroll
    while (x >= nwg) x -= nwg;
    return x;
}
// Parallel multi-flag wait: each active thread polls tile_flags[idx] for its expected_tag (L2-hot glc=1, slc=0).
// All threads in the WG MUST call this. Set inv_l1=true only if subsequent reads bypass glc=1.
__device__ __forceinline__ void tile_flag_wait_par(uint64_t bar_base, uint32_t idx, bool active,
                                                   uint32_t expected_tag, uint32_t* status, bool inv_l1 = false) {
    if (active) {
        GPtr<const uint32_t> fp = as_gptr<const uint32_t>(bar_base) + 64u + idx;
        const uint64_t t0 = vegajet::vmar::ar_clock();
        #pragma nounroll
        for (uint32_t spin = 0u; static_cast<int32_t>(ld_u32_glc(fp) - expected_tag) < 0; ++spin) {
            if (vegajet::vmar::ar_clock() - t0 >= kSpinTimeoutTicks || vegajet::vmar::ar_spin_abort(status, spin)) {
                vegajet::vmar::ar_note_site(status, vegajet::vmar::kSiteTileFlagPar, idx, expected_tag);
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    if (inv_l1) asm volatile("buffer_wbinvl1" ::: "memory");
}

// Coherent Q8 quantization of a 32-element half-wave into LDS (packed 32-bit stores, zero ds_write_b8!)
__device__ __forceinline__ void quant_q8_32(uint32_t blk, uint32_t col, uint32_t cols, float v,
                                            int8_t* q, float* sc, uint32_t sub, float scale_mul = 1.0f) {
    const float mx = warp32_max(fabsf(v));
    const float d = mx * (1.0f / 127.0f) * scale_mul;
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

__device__ __forceinline__ void quant_q8_32_g(uint32_t blk, uint32_t col, uint32_t cols, float v,
                                              GPtr<int8_t> q, GPtr<float> sc, uint32_t sub, float scale_mul = 1.0f) {
    const float mx = warp32_max(fabsf(v));
    const float d = mx * (1.0f / 127.0f) * scale_mul;
    const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv))))));
    const uint32_t b1 = __shfl_down(b0, 1, 32);
    const uint32_t b2 = __shfl_down(b0, 2, 32);
    const uint32_t b3 = __shfl_down(b0, 3, 32);
    if ((sub & 3u) == 0u && col < cols) {
        reinterpret_cast<GPtr<uint32_t>>(q)[col >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (sub == 0u) sc[blk] = d;
}

__device__ __forceinline__ void quant_sub4_32(uint32_t blk, uint32_t col, uint32_t cols, float v,
                                              uint8_t* q, float* sc, uint32_t sub) {
    const float mx = warp32_max(fabsf(v));
    const float d = mx * (1.0f / 7.0f);
    const float inv = mx > 0.0f ? (7.0f / mx) : 0.0f;
    const int32_t c = (col < cols) ? max(-7, min(7, __float2int_rn(v * inv))) : 0;
    const int32_t sum = static_cast<int32_t>(warp32_sum(static_cast<float>(c)));
    const uint32_t nib = static_cast<uint32_t>(c) & 0xfu;
    const uint32_t hi = __shfl_down(nib, 1, 32);
    if ((sub & 1u) == 0u) q[blk * 16u + (sub >> 1)] = static_cast<uint8_t>(nib | (hi << 4));
    if (sub == 0u) { sc[blk * 2u] = d; sc[blk * 2u + 1u] = d * static_cast<float>(sum); }
}

// 4-SGPR MUBUF Q8 GEMV: 2-row/WG mode with LDS x/xd preload + 2x contiguous prefetch
__device__ __forceinline__ void mubuf_gemv_q8_2r(uint64_t w_va, uint64_t s_va, uint64_t x_va, uint64_t xd_va,
                                                 uint64_t y_va, uint32_t rows, uint32_t cols,
                                                 uint32_t wg, uint32_t nwg, uint32_t /*tid_in*/,
                                                 uint4* s_xq, float* s_xd) {
    const uint32_t tid = fresh_tid();
    if (wg * 2u >= rows) return;
    __shared__ float s_part[4];
    const uint32_t nb = cols >> 5, n16 = cols >> 4;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
    const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
    for (uint32_t t = tid; t < n16; t += kThreads) {
        const uint4 xv = mubuf_x4_glc(srd_x, t << 4);
#if VJ_DENSE_W4
        s_xq[t] = perm_x16_for_w4(xv);
#else
        s_xq[t] = xv;
#endif
    }
    for (uint32_t b = tid; b < nb; b += kThreads) s_xd[b] = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
    __syncthreads();
    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(s_va);
    GPtr<float> y = as_gptr<float>(y_va);
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    const uint32_t half_w = wave >> 1, local_t = tid & 127u;  // 2 rows/WG, 128 threads/row
    for (uint32_t r_base = wg * 2u; r_base < rows; r_base += nwg * 2u) {
        const uint32_t r = r_base + half_w;
        float a = 0.0f;
        if (r < rows) {
            GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(r) * nb;
#if VJ_DENSE_W4
            const uint32_t row_off = r * (cols >> 1);
            for (uint32_t b = local_t; b < nb; b += 128u) {
                const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (b << 4));
                a = fmaf(static_cast<float>(dot32_w4_a8(w0, s_xq[b * 2u], s_xq[b * 2u + 1u])), f16(wdr[b]) * s_xd[b], a);
            }
#else
            const uint32_t row_off = r * cols;
            for (uint32_t t = local_t; t < n16; t += 256u) {
                const uint32_t t1 = t + 128u;
                const bool h1 = (t1 < n16);
                const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (t << 4));
                const uint4 w1 = h1 ? mubuf_x4_nt(srd_w, row_off + (t1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t b0 = t >> 1;
                const uint16_t wd0 = wdr[b0];
                const uint16_t wd1 = h1 ? wdr[t1 >> 1] : 0u;
                const uint4 x0 = s_xq[t];
                int32_t d0 = dot4(w0.x, x0.x);
                d0 = dot4(w0.y, x0.y, d0);
                d0 = dot4(w0.z, x0.z, d0);
                d0 = dot4(w0.w, x0.w, d0);
                a = fmaf(static_cast<float>(d0), f16(wd0) * s_xd[b0], a);
                if (h1) {
                    const uint32_t b1 = t1 >> 1;
                    const uint4 x1 = s_xq[t1];
                    int32_t d1 = dot4(w1.x, x1.x);
                    d1 = dot4(w1.y, x1.y, d1);
                    d1 = dot4(w1.z, x1.z, d1);
                    d1 = dot4(w1.w, x1.w, d1);
                    a = fmaf(static_cast<float>(d1), f16(wd1) * s_xd[b1], a);
                }
            }
#endif
            a = wave_sum(a);
        }
        if (lane == 0u) s_part[wave] = a;
        __syncthreads();
        if (tid < 2u && (r_base + tid) < rows) y[r_base + tid] = s_part[tid * 2u] + s_part[tid * 2u + 1u];
        __syncthreads();
    }
}

// 4-SGPR MUBUF Q8 GEMV: 1-WG/row small-row mode (e.g. ba 64x2048, k/v 512x2048)
__device__ __forceinline__ void mubuf_gemv_q8_1wg(uint64_t w_va, uint64_t s_va, uint64_t x_va, uint64_t xd_va,
                                                  uint64_t y_va, uint32_t rows, uint32_t cols,
                                                  uint32_t wg, uint32_t nwg, uint32_t /*tid_in*/) {
    const uint32_t tid = fresh_tid();
    if (wg * 2u >= rows) return;
    __shared__ float s_part[4];
    const uint32_t nb = cols >> 5, n16 = cols >> 4;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
    const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(s_va);
    GPtr<float> y = as_gptr<float>(y_va);
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    for (uint32_t r = wg; r < rows; r += nwg) {
        GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(r) * nb;
        float a = 0.0f;
#if VJ_DENSE_W4
        const uint32_t row_off = r * (cols >> 1);
        for (uint32_t b = tid; b < nb; b += kThreads) {
            const uint4 wv = mubuf_x4_nt(srd_w, row_off + (b << 4));
            const uint4 x0 = perm_x16_for_w4(mubuf_x4_glc(srd_x, b << 5));
            const uint4 x1 = perm_x16_for_w4(mubuf_x4_glc(srd_x, (b << 5) + 16u));
            const float xs = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
            a = fmaf(static_cast<float>(dot32_w4_a8(wv, x0, x1)), f16(wdr[b]) * xs, a);
        }
#else
        const uint32_t row_off = r * cols;
        for (uint32_t t = tid; t < n16; t += kThreads) {
            const uint4 wv = mubuf_x4_nt(srd_w, row_off + (t << 4));
            const uint4 xv = mubuf_x4_glc(srd_x, t << 4);
            const uint32_t b = t >> 1;
            const float xs = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
            int32_t d = dot4(wv.x, xv.x);
            d = dot4(wv.y, xv.y, d);
            d = dot4(wv.z, xv.z, d);
            d = dot4(wv.w, xv.w, d);
            a = fmaf(static_cast<float>(d), f16(wdr[b]) * xs, a);
        }
#endif
        a = wave_sum(a);
        if (lane == 0u) s_part[wave] = a;
        __syncthreads();
        if (tid == 0u) y[r] = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        __syncthreads();
    }
}

// 4-SGPR MUBUF Q8 GEMV: 8-row/WG streaming (100% contiguous 64B-aligned uint4 loads, 4x MLP, zero strided NT double-fetch!)
template <bool UseLds = false>
__device__ __forceinline__ void mubuf_gemv_q8_8r(uint64_t w_va, uint64_t s_va, uint64_t x_va, uint64_t xd_va,
                                                 uint64_t y_va, uint32_t rows, uint32_t cols,
                                                 uint32_t wg, uint32_t nwg, uint32_t /*tid_in*/,
                                                 uint4* s_xq = nullptr, float* s_xd = nullptr,
                                                 bool reuse_lds = false, bool end_sync = true) {
    const uint32_t tid = fresh_tid();
    const uint32_t nb = cols >> 5, n16 = cols >> 4;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
    const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    if constexpr (UseLds) {
        if (!reuse_lds) {
            const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
            for (uint32_t t = tid; t < n16; t += kThreads) {
                const uint4 xv = mubuf_x4_glc(srd_x, t << 4);
#if VJ_DENSE_W4
                s_xq[t] = perm_x16_for_w4(xv);
#else
                s_xq[t] = xv;
#endif
            }
            for (uint32_t b = tid; b < nb; b += kThreads) s_xd[b] = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
            __syncthreads();
        }
    }
    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(s_va);
    GPtr<float> y = as_gptr<float>(y_va);
    for (uint32_t r = wg * 8u + hw; r < rows; r += nwg * 8u) {
        GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(r) * nb;
        float a = 0.0f;
#if VJ_DENSE_W4
        const uint32_t row_off = r * (cols >> 1);
        for (uint32_t b = sub; b < nb; b += 32u) {
            const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (b << 4));
            uint4 xa, xb; float xs0;
            if constexpr (UseLds) { xa = s_xq[b * 2u]; xb = s_xq[b * 2u + 1u]; xs0 = s_xd[b]; }
            else {
                xa = perm_x16_for_w4(mubuf_x4_glc(srd_x, b << 5));
                xb = perm_x16_for_w4(mubuf_x4_glc(srd_x, (b << 5) + 16u));
                xs0 = mubuf_f32_glc(make_srd(xd_va), b << 2);
            }
            a = fmaf(static_cast<float>(dot32_w4_a8(w0, xa, xb)), f16(wdr[b]) * xs0, a);
        }
#else
        const uint32_t row_off = r * cols;
        for (uint32_t t = sub; t < n16; t += 64u) {
            const uint32_t t1 = t + 32u;
            const bool h1 = (t1 < n16);
            const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (t << 4));
            const uint4 w1 = h1 ? mubuf_x4_nt(srd_w, row_off + (t1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t b0 = t >> 1, b1 = t1 >> 1;
            const uint16_t s0 = wdr[b0];
            const uint16_t s1 = h1 ? wdr[b1] : 0u;
            uint4 x0; float xs0;
            if constexpr (UseLds) { x0 = s_xq[t]; xs0 = s_xd[b0]; }
            else { x0 = mubuf_x4_glc(srd_x, t << 4); xs0 = mubuf_f32_glc(make_srd(xd_va), b0 << 2); }
            int32_t d0 = dot4(w0.x, x0.x); d0 = dot4(w0.y, x0.y, d0); d0 = dot4(w0.z, x0.z, d0); d0 = dot4(w0.w, x0.w, d0);
            a = fmaf(static_cast<float>(d0), f16(s0) * xs0, a);
            if (h1) {
                uint4 x1; float xs1;
                if constexpr (UseLds) { x1 = s_xq[t1]; xs1 = s_xd[b1]; }
                else { x1 = mubuf_x4_glc(srd_x, t1 << 4); xs1 = mubuf_f32_glc(make_srd(xd_va), b1 << 2); }
                int32_t d1 = dot4(w1.x, x1.x); d1 = dot4(w1.y, x1.y, d1); d1 = dot4(w1.z, x1.z, d1); d1 = dot4(w1.w, x1.w, d1);
                a = fmaf(static_cast<float>(d1), f16(s1) * xs1, a);
            }
        }
#endif
        a = warp32_sum(a);
        if (sub == 0u) y[r] = a;
    }
    if constexpr (UseLds) { if (end_sync) __syncthreads(); }
}

// 4-SGPR MUBUF Q8 GEMV: 8-row/WG (1 Warp32/row, 2x contiguous prefetch) + direct 16B u32x4 FP16 BAR0 peer push in epilogue!
__device__ __forceinline__ bool mubuf_gemv_q8_8r_ar(uint64_t w_va, uint64_t s_va, uint64_t x_va, uint64_t xd_va,
                                                    uint64_t y_va, uint32_t rows, uint32_t cols,
                                                    uint64_t ar_va, uint32_t epoch_ovr,
                                                    uint32_t wg, uint32_t nwg,
                                                    uint4* s_xq, float* s_xd) {
    const uint32_t tid = fresh_tid();
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t nb = cols >> 5, n16 = cols >> 4;
    __shared__ vegajet::vmar::ArTileDesc ard;
    __shared__ float s_row8[8];
    bool direct_push = false;
    if (ar_va != 0ull) {
        if (tid < sizeof(vegajet::vmar::ArTileDesc) / 4u) {
            reinterpret_cast<uint32_t*>(&ard)[tid] = as_gptr<const uint32_t>(ar_va)[tid];
        }
    }
    {
        const __amdgpu_buffer_rsrc_t srd_x = make_srd(x_va);
        const __amdgpu_buffer_rsrc_t srd_xd = make_srd(xd_va);
        for (uint32_t t = tid; t < n16; t += kThreads) {
            const uint4 xv = mubuf_x4_glc(srd_x, t << 4);
#if VJ_DENSE_W4
            s_xq[t] = perm_x16_for_w4(xv);
#else
            s_xq[t] = xv;
#endif
        }
        for (uint32_t b = tid; b < nb; b += kThreads) s_xd[b] = __uint_as_float(mubuf_u32_glc(srd_xd, b << 2));
        asm volatile("" ::: "memory");
    }
    __syncthreads();
    if (ar_va != 0ull) {
        if (tid == 0u && epoch_ovr) ard.epoch = epoch_ovr;
        __syncthreads();
        const uint32_t tiles = vegajet::vmar::ar_tiles(ard);
        const uint32_t row_stride = vegajet::vmar::ar_row_stride(ard);
        direct_push = ((ard.reserved[0] & vegajet::vmar::kArFlagFp16Wire) != 0u) &&
                      (ard.n > 1u) && (ard.n <= 4u) && (ard.rows == rows) && (tiles <= nwg) &&
                      ((ard.rows & 7u) == 0u) && ((ard.tile_rows & 7u) == 0u) && ((row_stride & 7u) == 0u);
    }
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    const uint32_t pairs_row = direct_push ? (vegajet::vmar::ar_row_stride(ard) >> 1) : 0u;
    const uint64_t bank_p = direct_push ? (static_cast<uint64_t>(ard.epoch & 1u) * ard.n * pairs_row) : 0ull;
    const __amdgpu_buffer_rsrc_t srd_w = make_srd(w_va);
    GPtr<const uint16_t> wd = as_gptr<const uint16_t>(s_va);
    GPtr<float> y = as_gptr<float>(y_va);
    for (uint32_t r_base = wg * 8u; r_base < rows; r_base += nwg * 8u) {
        const uint32_t r = r_base + hw;
        float a = 0.0f;
        if (r < rows) {
            GPtr<const uint16_t> wdr = wd + static_cast<uint64_t>(r) * nb;
#if VJ_DENSE_W4
            const uint32_t row_off = r * (cols >> 1);
            for (uint32_t b = sub; b < nb; b += 64u) {
                const uint32_t b1 = b + 32u;
                const bool h1 = (b1 < nb);
                const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (b << 4));
                const uint4 w1 = h1 ? mubuf_x4_nt(srd_w, row_off + (b1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
                const uint16_t s0 = wdr[b];
                const uint16_t s1 = h1 ? wdr[b1] : 0u;
                a = fmaf(static_cast<float>(dot32_w4_a8(w0, s_xq[b * 2u], s_xq[b * 2u + 1u])), f16(s0) * s_xd[b], a);
                if (h1) a = fmaf(static_cast<float>(dot32_w4_a8(w1, s_xq[b1 * 2u], s_xq[b1 * 2u + 1u])), f16(s1) * s_xd[b1], a);
            }
#else
            const uint32_t row_off = r * cols;
            for (uint32_t t = sub; t < n16; t += 64u) {
                const uint32_t t1 = t + 32u;
                const bool h1 = (t1 < n16);
                const uint4 w0 = mubuf_x4_nt(srd_w, row_off + (t << 4));
                const uint4 w1 = h1 ? mubuf_x4_nt(srd_w, row_off + (t1 << 4)) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t b0 = t >> 1, b1 = t1 >> 1;
                const uint16_t s0 = wdr[b0];
                const uint16_t s1 = h1 ? wdr[b1] : 0u;
                const uint4 x0 = s_xq[t];
                int32_t d0 = dot4(w0.x, x0.x); d0 = dot4(w0.y, x0.y, d0); d0 = dot4(w0.z, x0.z, d0); d0 = dot4(w0.w, x0.w, d0);
                a = fmaf(static_cast<float>(d0), f16(s0) * s_xd[b0], a);
                if (h1) {
                    const uint4 x1 = s_xq[t1];
                    int32_t d1 = dot4(w1.x, x1.x); d1 = dot4(w1.y, x1.y, d1); d1 = dot4(w1.z, x1.z, d1); d1 = dot4(w1.w, x1.w, d1);
                    a = fmaf(static_cast<float>(d1), f16(s1) * s_xd[b1], a);
                }
            }
#endif
            a = warp32_sum(a);
            if (sub == 0u) {
                y[r] = a;
                s_row8[hw] = a;
            }
        }
        if (direct_push) {
            __syncthreads();
            if (tid == 0u) {
                const __half2 h0 = __float22half2_rn(make_float2(s_row8[0], s_row8[1]));
                const __half2 h1 = __float22half2_rn(make_float2(s_row8[2], s_row8[3]));
                const __half2 h2 = __float22half2_rn(make_float2(s_row8[4], s_row8[5]));
                const __half2 h3 = __float22half2_rn(make_float2(s_row8[6], s_row8[7]));
                const u32x4 pv = {
                    *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3)
                };
                const uint32_t q_off = r_base >> 3;
                for (uint32_t c = 0u; c < ard.n; ++c) {
                    if (c == ard.me) continue;
                    GPtr<uint32_t> dst = as_gptr<uint32_t>(ard.peer_rx[c]) + bank_p + static_cast<uint64_t>(ard.me) * pairs_row;
                    __builtin_nontemporal_store(pv, reinterpret_cast<GPtr<u32x4>>(dst) + q_off);
                }
            }
            __syncthreads();
        }
    }
    return direct_push;
}


// Single-flag BAR0 P2P AllReduce (direct-pushed FP16 in GEMV epilogue -> 0 pre-AR bar_glc, 0 partial push re-read!) + register-fused float4 HcPost+ss!
static __device__ __forceinline__ bool ar_tile_hcpost_ss_leaf(
    uint64_t ar_va, uint32_t epoch_ovr, uint64_t hc_va, uint64_t inj_va, uint64_t ss_out_va,
    uint32_t hc_n, uint32_t cols, uint64_t bar_base, uint32_t bar_slot,
    uint32_t wg, uint32_t nwg, uint32_t* status, bool /*already_pushed*/ = true) {
    const uint32_t tid = fresh_tid();
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    __shared__ vegajet::vmar::ArTileDesc d;
    __shared__ float s_pw[8];
    __shared__ float s_wsum[4];
    __shared__ uint32_t s_ok;
    if (tid < sizeof(vegajet::vmar::ArTileDesc) / 4u) {
        reinterpret_cast<uint32_t*>(&d)[tid] = as_gptr<const uint32_t>(ar_va)[tid];
    }
    if (hc_n > 1u && inj_va && tid < hc_n && tid < 8u) {
        GPtr<const float> inj_p = as_gptr<const float>(inj_va);
        s_pw[tid] = 2.0f / (1.0f + __expf(-ld_f32_glc_pipe(&inj_p[tid]) * (1.0f / static_cast<float>(hc_n))));
    }
    __syncthreads();
    if (tid == 0u && epoch_ovr) d.epoch = epoch_ovr;
    __syncthreads();
    const uint32_t tiles = vegajet::vmar::ar_tiles(d);
    const uint32_t row_stride = vegajet::vmar::ar_row_stride(d);
    const bool fast_fp16 = ((d.reserved[0] & vegajet::vmar::kArFlagFp16Wire) != 0u) &&
                           (d.n > 1u) && (d.n <= 4u) && (d.rows == cols) && (tiles <= nwg) &&
                           ((d.rows & 7u) == 0u) && ((d.tile_rows & 7u) == 0u) && ((row_stride & 7u) == 0u);
    if (fast_fp16) {
        const uint32_t t = wg;
        const uint32_t r0 = t * d.tile_rows;
        const uint32_t r1 = (r0 + d.tile_rows < d.rows) ? (r0 + d.tile_rows) : d.rows;
        const uint32_t pairs_row = row_stride >> 1;
        const uint64_t bank_p = static_cast<uint64_t>(d.epoch & 1u) * d.n * pairs_row;
        const __amdgpu_buffer_rsrc_t srd_part = make_srd(d.partial);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __threadfence_system();
        __syncthreads();
        // 1. Single arrival counter across all nwg WGs -> 1 UC PCIe flag/remote peer + 1 L2 local_done flag!
        GPtr<uint32_t> arr_p = as_gptr<uint32_t>(bar_base + (bar_slot == 0u ? 128ull : 0ull) + 32ull);
        if (tid == 0u) {
            const uint32_t arr = __atomic_fetch_add(arr_p, 1u, __ATOMIC_RELAXED) + 1u;
            if (arr == nwg) {
                __atomic_store_n(arr_p, 0u, __ATOMIC_RELAXED);
                __threadfence_system();
                const uint64_t foff = static_cast<uint64_t>(d.me) * vegajet::vmar::kPeerFlagU32Stride;
                for (uint32_t c = 0u; c < d.n; ++c) {
                    if (c == d.me) continue;
                    __atomic_store_n(as_gptr<uint32_t>(d.peer_flag[c]) + foff, d.epoch, __ATOMIC_RELEASE);
                }
                st_u32_glc(arr_p + 1u, d.epoch);
            }
        }
        if (wg >= tiles) return true;
        if (tid == 0u) {
            // 2. Spin on local_done + remote peers' single flag (c != d.me)!
            constexpr uint64_t kTimeoutTicks = 200000000ULL;
            const uint64_t t0 = vegajet::vmar::ar_clock();
            uint32_t ok = 1u;
            for (uint32_t spin = 0u; static_cast<int32_t>(ld_u32_glc(arr_p + 1u) - d.epoch) < 0; ++spin) {
                if ((vegajet::vmar::ar_clock() - t0) >= kTimeoutTicks || vegajet::vmar::ar_spin_abort(status, spin)) {
                    vegajet::vmar::ar_note_site(status, vegajet::vmar::kSiteStraightLocal, d.me, d.epoch);
                    ok = 0u; break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
            for (uint32_t c = 0u; c < d.n && ok; ++c) {
                if (c == d.me) continue;
                GPtr<const uint32_t> fp = as_gptr<const uint32_t>(d.flag) + static_cast<uint64_t>(c) * vegajet::vmar::kPeerFlagU32Stride;
                for (uint32_t spin = 0u; static_cast<int32_t>(ld_u32_glc(fp) - d.epoch) < 0; ++spin) {
                    if ((vegajet::vmar::ar_clock() - t0) >= kTimeoutTicks || vegajet::vmar::ar_spin_abort(status, spin)) {
                        vegajet::vmar::ar_note_site(status, vegajet::vmar::kSiteStraightPeer, c, d.epoch);
                        ok = 0u; break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            s_ok = ok;
        }
        __syncthreads();
        if (!s_ok) { if (tid == 0u && status) atomicOr(status, 2u); return false; }
        // 4. Register-fused Reduce (canonical rank order 0..n-1) + float4 HcPost + wave64 ss (ZERO d.out HBM2 round-trip!)
        const uint32_t n4 = (r1 - r0) >> 2;
        if (tid < 64u && tid < n4) {
            const uint32_t r = r0 + (tid << 2);
            const uint32_t p2 = r >> 2;
            const float4 lp_raw = mubuf_f32x4_glc(srd_part, r << 2);
            const float2 l01 = __half22float2(__float22half2_rn(make_float2(lp_raw.x, lp_raw.y)));
            const float2 l23 = __half22float2(__float22half2_rn(make_float2(lp_raw.z, lp_raw.w)));
            GPtr<const uint2> rx2 = reinterpret_cast<GPtr<const uint2>>(as_gptr<const uint32_t>(d.rx) + bank_p);
            const uint64_t p2_stride = pairs_row >> 1;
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
                    if (c == d.me) {
                        f01 = l01; f23 = l23;
                    } else {
                        uint2 wc;
                        asm volatile("global_load_dwordx2 %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)\n"
                                     : "=&v"(wc) : "v"(rx2 + static_cast<uint64_t>(c) * p2_stride + p2) : "memory");
                        f01 = __half22float2(*reinterpret_cast<const __half2*>(&wc.x));
                        f23 = __half22float2(*reinterpret_cast<const __half2*>(&wc.y));
                    }
                    mv.x += f01.x; mv.y += f01.y; mv.z += f23.x; mv.w += f23.y;
                }
            }
            const __amdgpu_buffer_rsrc_t srd_hc = make_srd(hc_va);
            GPtr<float4> hc4 = as_gptr<float4>(hc_va);
            for (uint32_t s = 0u; s < hc_n; ++s) {
                const float pw = (hc_n > 1u) ? s_pw[s] : 1.0f;
                const uint32_t idx = s * cols + r;
                float4 hv = mubuf_f32x4_glc(srd_hc, idx << 2);
                hv.x = fmaf(mv.x, pw, hv.x);
                hv.y = fmaf(mv.y, pw, hv.y);
                hv.z = fmaf(mv.z, pw, hv.z);
                hv.w = fmaf(mv.w, pw, hv.w);
                hc4[idx >> 2] = hv;
                if (ss_out_va != 0ull && s < 4u) {
                    const float ss = wave_sum(fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, hv.w * hv.w))));
                    if (tid == 0u) as_gptr<float>(ss_out_va)[s * tiles + t] = ss;
                }
            }
        }
        return true;
    }
    if (wg >= tiles) return true;
    // Generic F32 fallback (only when FP16 wire fast path is disabled)
    asm volatile("buffer_wbinvl1" ::: "memory");
    const uint64_t bank_f = static_cast<uint64_t>(d.epoch & 1u) * d.n * row_stride;
    for (uint32_t t = wg; t < tiles; t += nwg) {
        const uint32_t r0 = t * d.tile_rows;
        const uint32_t r1 = (r0 + d.tile_rows < d.rows) ? (r0 + d.tile_rows) : d.rows;
        for (uint32_t c = 0u; c < d.n; ++c) {
            GPtr<float> dst = as_gptr<float>(d.peer_rx[c]) + bank_f + static_cast<uint64_t>(d.me) * row_stride;
            for (uint32_t r = r0 + tid; r < r1; r += kThreads) dst[r] = as_gptr<const float>(d.partial)[r];
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0u) vegajet::vmar::ar_post_flags(d, t);
    }
    GPtr<float> hc = as_gptr<float>(hc_va);
    for (uint32_t t = wg; t < tiles; t += nwg) {
        if (tid == 0u) s_ok = vegajet::vmar::ar_wait_tile(d, t, status) ? 1u : 0u;
        __syncthreads();
        if (!s_ok) { if (tid == 0u && status) atomicOr(status, 2u); return false; }
        asm volatile("buffer_wbinvl1" ::: "memory");
        const uint32_t r0 = t * d.tile_rows;
        const uint32_t r1 = (r0 + d.tile_rows < d.rows) ? (r0 + d.tile_rows) : d.rows;
        GPtr<const float> rx_f = as_gptr<const float>(d.rx) + bank_f;
        for (uint32_t r = r0 + tid; r < r1; r += kThreads) {
            float acc = 0.0f;
            for (uint32_t c = 0u; c < d.n; ++c) acc += rx_f[static_cast<uint64_t>(c) * row_stride + r];
            as_gptr<float>(d.out)[r] = acc;
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        GPtr<const float> mo = as_gptr<const float>(d.out);
        for (uint32_t s = 0u; s < hc_n; ++s) {
            const float pw = (hc_n > 1u) ? s_pw[s] : 1.0f;
            float ss = 0.0f;
            for (uint32_t r = r0 + tid; r < r1; r += kThreads) {
                const float x = fmaf(ld_f32_glc_pipe(&mo[r]), pw, ld_f32_glc_pipe(&hc[s * cols + r]));
                hc[s * cols + r] = x;
                ss = fmaf(x, x, ss);
            }
            if (ss_out_va != 0ull && s < 4u) {
                const float ws = wave_sum(ss);
                if (lane == 0u) s_wsum[wave] = ws;
                __syncthreads();
                if (tid == 0u) as_gptr<float>(ss_out_va)[s * tiles + t] = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
                __syncthreads();
            }
        }
    }
    return true;
}

static __device__ __forceinline__ bool ar_tile_hcpost_ss(
    uint64_t ar_va, uint32_t epoch_ovr, uint64_t hc_va, uint64_t inj_va, uint64_t ss_out_va,
    uint32_t hc_n, uint32_t cols, uint64_t bar_base, uint32_t bar_slot, uint32_t sense,
    uint32_t wg, uint32_t nwg, uint32_t* status, bool do_bar, bool already_pushed = false) {
    if (!ar_tile_hcpost_ss_leaf(ar_va, epoch_ovr, hc_va, inj_va, ss_out_va, hc_n, cols, bar_base, bar_slot, wg, nwg, status, already_pushed))
        return false;
    return do_bar ? bar_glc(bar_base, bar_slot, nwg, sense, status) : true;
}

__device__ __forceinline__ bool ar_tile_straight_sync(uint64_t ar_va, uint32_t epoch_ovr, uint64_t bar_base,
                                                      uint32_t bar_slot, uint32_t sense,
                                                      uint32_t wg, uint32_t nwg, uint32_t /*tid_in*/, uint32_t* status,
                                                      bool /*wake_all*/ = true) {
    const uint32_t tid = fresh_tid();
    __shared__ vegajet::vmar::ArTileDesc d;
    if (tid < sizeof(vegajet::vmar::ArTileDesc) / 4u) {
        reinterpret_cast<uint32_t*>(&d)[tid] = as_gptr<const uint32_t>(ar_va)[tid];
    }
    __syncthreads();
    if (tid == 0u && epoch_ovr) d.epoch = epoch_ovr;
    __syncthreads();
    const uint32_t tiles = vegajet::vmar::ar_tiles(d);
    if (wg < tiles) {
        asm volatile("buffer_wbinvl1" ::: "memory");  // coherent read of d.partial written before bar_glc
        for (uint32_t t = wg; t < tiles; t += nwg) {
            vegajet::vmar::ar_push_tile(d, t, tid, kThreads);
            __syncthreads();
            if (tid == 0u) vegajet::vmar::ar_post_flags(d, t);
        }
        __shared__ uint32_t ar_ok;
        for (uint32_t t = wg; t < tiles; t += nwg) {
            if (tid == 0u) ar_ok = vegajet::vmar::ar_wait_tile(d, t, status) ? 1u : 0u;
            __syncthreads();
            if (!ar_ok) { if (tid == 0u && status) atomicOr(status, 2u); return false; }
            asm volatile("buffer_wbinvl1" ::: "memory");
            vegajet::vmar::ar_reduce_tile(d, t, tid, kThreads);
            __syncthreads();
        }
    }
    return bar_glc(bar_base, bar_slot, nwg, sense, status);
}

}  // namespace

#ifdef VJ_VM_LEAN
#define VJ_PROF_STAMP(pva_ptr, idx, wg, tid) do { const void* _p = (pva_ptr); asm volatile("" : "+s"(_p) :: "memory"); } while (0)
#define VJ_PROF_ENABLED 0
#else
static __device__ __attribute__((noinline)) void prof_stamp(const uint64_t* pva_ptr, uint32_t idx, uint32_t wg, uint32_t tid) {
    if (__builtin_expect(wg == 0u && tid == 0u, 0)) {
        const uint64_t pva = *reinterpret_cast<const volatile uint64_t*>(pva_ptr);
        if (pva) as_gptr<uint64_t>(pva)[idx] = __builtin_amdgcn_s_memrealtime();
    }
}
#define VJ_PROF_STAMP(pva_ptr, idx, wg, tid) prof_stamp((pva_ptr), (idx), (wg), (tid))
#define VJ_PROF_ENABLED 1
#endif
// ====================================================================================================


// ====================================================================================================
// Task 09: single-launch fused Ling straight LM head.
//   final_rmsnorm(x + res) -> Q8_1 in LDS -> Q8_0 DP4A GEMV -> Wave64/DPP argmax -> BAR0 tropical.
// Descriptor reuse (HeadStraightDesc):
//   hc_buf          = delta/x FP32 [d]
//   hc_out.xn       = residual FP32 [d] in/out (x folded in)
//   hc_out.norm_w   = gamma FP32 [d] or 0 (absorbed into block scales)
//   lm_w / lm_s     = output.weight Q8 rows / FP16 scales
//   part_val/idx    = [2*nwg] FP32/u32 scratch
//   out_next        = &IoBlock::next
//   peer_pair/flag  = BAR0 mailboxes (8-byte ArgmaxPair, bank = epoch & 1)
// ====================================================================================================
__device__ __forceinline__ float wave_sum_exact(float x) {
    x += __shfl_xor(x, 32, 64);
    x += swz32<0x401F>(x);
    x += swz32<0x201F>(x);
    x += swz32<0x101F>(x);
    x += swz32<0x081F>(x);
    return x + swz32<0x041F>(x);
}
__device__ __forceinline__ void g_st_f32(GPtr<float> p, float v) {
    asm volatile("global_store_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" :: "v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ void g_st_u32(GPtr<uint32_t> p, uint32_t v) {
    asm volatile("global_store_dword %0, %1, off glc\n\ts_waitcnt vmcnt(0)\n" :: "v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ uint32_t g_ld_rx_u32(uint64_t va) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(va) : "memory");
    return v;
}
__device__ __forceinline__ void g_st_u128(uint64_t va, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    *as_gptr<uint4>(va) = make_uint4(a, b, c, d);
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
}

template <bool W4>
static __device__ __forceinline__ void ling_head_body(
    const HeadStraightDesc* __restrict__ d, uint32_t sense_in, uint32_t* __restrict__ status) {
    const uint32_t sense = (sense_in & 3u) + 1u;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5, lane = tid & 63u, wave = tid >> 6;
    asm volatile("buffer_wbinvl1_vol" ::: "memory");

    __shared__ HeadXStage xs;
    __shared__ float s_xd[128];
    __shared__ int32_t s_xs[128];
    __shared__ float s_sum[4];
    __shared__ float s_bv[16];
    __shared__ uint32_t s_bi[16];

    const uint32_t cols = d->d, nb = cols >> 5;
    GPtr<const float> xp = as_gptr<const float>(d->hc_buf);
    GPtr<float> rp = as_gptr<float>(d->hc_out.xn);
    GPtr<const float> gp = as_gptr<const float>(d->hc_out.norm_w);
    const bool has_g = d->hc_out.norm_w != 0ull;

    // final_rmsnorm(x + res) (ArResRmsQ8 bit-exact order), writes folded residual back
    float ss = 0.0f;
    for (uint32_t i = tid; i < cols; i += kThreads) {
        const float v = xp[i] + rp[i];
        ss = fmaf(v, v, ss);
    }
    ss = wave_sum_exact(ss);
    if (lane == 0u) s_sum[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / static_cast<float>(cols) + d->eps);

    // Quantise to Q8_1 directly into the SoA LDS staging (conflict-free 16 B chunk reads).
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = (c < cols) ? (xp[c] + rp[c]) : 0.0f;
        if (has_g) v = (c < cols) ? (v * inv * gp[c]) : 0.0f;
        const float mx = warp32_max(fabsf(v));
        const float dd = mx * (1.0f / 127.0f) * (has_g ? 1.0f : inv);
        const float id = mx > 0.0f ? (127.0f / mx) : 0.0f;
        int32_t qv = __float2int_rn(v * id);
        qv = max(-127, min(127, qv));
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv)));
        const uint32_t b1 = __shfl_down(b0, 1, 32);
        const uint32_t b2 = __shfl_down(b0, 2, 32);
        const uint32_t b3 = __shfl_down(b0, 3, 32);
        if ((sub & 3u) == 0u) {
            const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            if (sub < 16u) reinterpret_cast<uint32_t*>(&xs.a[b])[sub >> 2] = packed;
            else reinterpret_cast<uint32_t*>(&xs.b[b])[(sub - 16u) >> 2] = packed;
        }
        if (sub == 0u) s_xd[b] = dd;
        if constexpr (W4) {
            // 8*sum(block int8) for the XOR-8 dot identity (exact integer sum in FP32).
            const int32_t qsum = static_cast<int32_t>(warp32_sum(static_cast<float>(qv)));
            if (sub == 0u) s_xs[b] = static_cast<int32_t>(static_cast<uint32_t>(qsum) << 3);
        }
    }
    if constexpr (W4) {
        // permute each 16-byte activation chunk in place (same as perm_x16_for_w4 on the global stage)
        __syncthreads();
        if (tid < nb) {
            xs.a[tid] = perm_x16_for_w4(xs.a[tid]);
            xs.b[tid] = perm_x16_for_w4(xs.b[tid]);
        }
    }
    __syncthreads();

    const uint32_t vocab = d->vocab_local;
    if (sub == 0u) {
        s_bv[hw] = -INFINITY; s_bi[hw] = 0xffffffffu;
        s_bv[8u + hw] = -INFINITY; s_bi[8u + hw] = 0xffffffffu;
    }
    if constexpr (W4) {
        // 2 rows x 2 blocks in flight per half-wave: 4 independent buffer_load_dwordx4
        // per outer step (row A/B at b and b+32).  Every lane keeps the baseline block
        // order sub, sub+32, sub+64 for its row, so all row scores are bit-identical.
        const uint32_t stride = cols >> 1;   // row bytes
        const uint32_t nb2 = nb << 1;        // row scale bytes
        const __amdgpu_buffer_rsrc_t sw0 = make_srd(d->lm_w);
        const __amdgpu_buffer_rsrc_t sw1 = make_srd(d->lm_w + stride);
        const __amdgpu_buffer_rsrc_t ss0 = make_srd(d->lm_s);
        const __amdgpu_buffer_rsrc_t ss1 = make_srd(d->lm_s + nb2);
        const uint32_t grp_w = stride << 1;
        const uint32_t step_rows = nwg << 4;
        const uint32_t step_w = step_rows * stride;
        uint32_t r0 = (wg << 4) + (hw << 1);
        uint32_t roff = (wg * 16u) * stride + hw_scale8(hw, grp_w);
        const uint32_t full = vocab & ~1u;
        for (; r0 < full; r0 += step_rows, roff += step_w) {
            float a0 = 0.0f, a1 = 0.0f;
            uint32_t b = sub;
            for (; b + 32u < nb; b += 64u) {
                const uint32_t v = roff + (b << 4);
                uint4 wA0 = mubuf_x4_nt(sw0, v);
                uint4 wB0 = mubuf_x4_nt(sw1, v);
                uint4 wA1 = mubuf_x4_nt(sw0, v + 512u);
                uint4 wB1 = mubuf_x4_nt(sw1, v + 512u);
                uint32_t t0 = wA0.x, t1 = wB0.x, t2 = wA1.x, t3 = wB1.x;
                asm volatile("" : "+v"(t0), "+v"(t1), "+v"(t2), "+v"(t3));
                wA0.x = t0; wB0.x = t1; wA1.x = t2; wB1.x = t3;
                const uint32_t vs = v >> 3;
                {
                    const uint4 xa = xs.a[b];
                    const uint4 xb = xs.b[b];
                    const int32_t sx = s_xs[b];
                    const float xd = s_xd[b];
                    const uint32_t qA = mubuf_u16(ss0, vs);
                    const uint32_t qB = mubuf_u16(ss1, vs);
                    a0 = fmaf(static_cast<float>(dot32_w4_xor(wA0, xa, xb) - sx), f16(static_cast<uint16_t>(qA)) * xd, a0);
                    a1 = fmaf(static_cast<float>(dot32_w4_xor(wB0, xa, xb) - sx), f16(static_cast<uint16_t>(qB)) * xd, a1);
                }
                {
                    const uint32_t b1 = b + 32u;
                    const uint4 xa = xs.a[b1];
                    const uint4 xb = xs.b[b1];
                    const int32_t sx = s_xs[b1];
                    const float xd = s_xd[b1];
                    const uint32_t qA = mubuf_u16(ss0, vs + 64u);
                    const uint32_t qB = mubuf_u16(ss1, vs + 64u);
                    a0 = fmaf(static_cast<float>(dot32_w4_xor(wA1, xa, xb) - sx), f16(static_cast<uint16_t>(qA)) * xd, a0);
                    a1 = fmaf(static_cast<float>(dot32_w4_xor(wB1, xa, xb) - sx), f16(static_cast<uint16_t>(qB)) * xd, a1);
                }
            }
            for (; b < nb; b += 64u) {
                const uint32_t v = roff + (b << 4);
                uint4 wA0 = mubuf_x4_nt(sw0, v);
                uint4 wB0 = mubuf_x4_nt(sw1, v);
                uint32_t t0 = wA0.x, t1 = wB0.x;
                asm volatile("" : "+v"(t0), "+v"(t1));
                wA0.x = t0; wB0.x = t1;
                const uint32_t vs = v >> 3;
                const uint4 xa = xs.a[b];
                const uint4 xb = xs.b[b];
                const int32_t sx = s_xs[b];
                const float xd = s_xd[b];
                const uint32_t qA = mubuf_u16(ss0, vs);
                const uint32_t qB = mubuf_u16(ss1, vs);
                a0 = fmaf(static_cast<float>(dot32_w4_xor(wA0, xa, xb) - sx), f16(static_cast<uint16_t>(qA)) * xd, a0);
                a1 = fmaf(static_cast<float>(dot32_w4_xor(wB0, xa, xb) - sx), f16(static_cast<uint16_t>(qB)) * xd, a1);
            }
            a0 = warp32_sum(a0); a1 = warp32_sum(a1);
            if (sub == 0u) {
                float bv = s_bv[hw], bv2 = s_bv[8u + hw];
                uint32_t bi = s_bi[hw], bi2 = s_bi[8u + hw];
                VJ_TOP2_ADD(a0, r0, bv, bv2, bi, bi2);
                VJ_TOP2_ADD(a1, r0 + 1u, bv, bv2, bi, bi2);
                s_bv[hw] = bv; s_bv[8u + hw] = bv2;
                s_bi[hw] = bi; s_bi[8u + hw] = bi2;
            }
        }
        if (full != vocab && wg == 0u && (fresh_tid() >> 5) == 0u) {
            const uint32_t tid_t = fresh_tid();
            const uint32_t sub_t = tid_t & 31u;
            uint32_t roff_t = full * stride;
            for (uint32_t r = full; r < vocab; ++r, roff_t += stride) {
                float a = 0.0f;
                for (uint32_t b = sub_t; b < nb; b += 32u) {
                    const uint32_t v0 = roff_t + (b << 4);
                    const uint4 w0 = mubuf_x4_nt(sw0, v0);
                    const uint32_t q0 = mubuf_u16(ss0, v0 >> 3);
                    const uint4 xa = xs.a[b];
                    const uint4 xb = xs.b[b];
                    const int32_t sx = s_xs[b];
                    const float xd = s_xd[b];
                    a = fmaf(static_cast<float>(dot32_w4_xor(w0, xa, xb) - sx), f16(static_cast<uint16_t>(q0)) * xd, a);
                }
                a = warp32_sum(a);
                if (sub_t == 0u) {
                    float bv = s_bv[0], bv2 = s_bv[8];
                    uint32_t bi = s_bi[0], bi2 = s_bi[8];
                    VJ_TOP2_ADD(a, r, bv, bv2, bi, bi2);
                    s_bv[0] = bv; s_bv[8] = bv2; s_bi[0] = bi; s_bi[8] = bi2;
                }
            }
        }
    } else {
        // Q8: 2 rows in flight = 4 buffer_load_dwordx4 per 32-byte block, shared LDS x.
        const uint32_t stride = cols;
        const uint32_t nb2 = nb << 1;
        const __amdgpu_buffer_rsrc_t sw0 = make_srd(d->lm_w);
        const __amdgpu_buffer_rsrc_t sw1 = make_srd(d->lm_w + stride);
        const __amdgpu_buffer_rsrc_t ss0 = make_srd(d->lm_s);
        const __amdgpu_buffer_rsrc_t ss1 = make_srd(d->lm_s + nb2);
        const uint32_t grp_w = stride << 1;
        const uint32_t step_rows = nwg << 4;
        const uint32_t step_w = step_rows * stride;
        uint32_t r0 = (wg << 4) + (hw << 1);
        uint32_t roff = (wg * 16u) * stride + hw_scale8(hw, grp_w);
        const uint32_t full = vocab & ~1u;
        for (; r0 < full; r0 += step_rows, roff += step_w) {
            float a0 = 0.0f, a1 = 0.0f;
            for (uint32_t b = sub; b < nb; b += 32u) {
                const uint32_t v = roff + (b << 5);
                uint4 w00 = mubuf_x4_nt(sw0, v);
                uint4 w01 = mubuf_x4_nt(sw0, v + 16u);
                uint4 w10 = mubuf_x4_nt(sw1, v);
                uint4 w11 = mubuf_x4_nt(sw1, v + 16u);
                uint32_t t0 = w00.x, t1 = w01.x, t2 = w10.x, t3 = w11.x;
                asm volatile("" : "+v"(t0), "+v"(t1), "+v"(t2), "+v"(t3));
                w00.x = t0; w01.x = t1; w10.x = t2; w11.x = t3;
                const uint32_t vs = v >> 4;
                const uint32_t q0 = mubuf_u16(ss0, vs);
                const uint32_t q1 = mubuf_u16(ss1, vs);
                const uint4 xa = xs.a[b];
                const uint4 xb = xs.b[b];
                const float xd = s_xd[b];
                int32_t d0 = dot4(w00.x, xa.x);
                d0 = dot4(w00.y, xa.y, d0); d0 = dot4(w00.z, xa.z, d0); d0 = dot4(w00.w, xa.w, d0);
                d0 = dot4(w01.x, xb.x, d0); d0 = dot4(w01.y, xb.y, d0);
                d0 = dot4(w01.z, xb.z, d0); d0 = dot4(w01.w, xb.w, d0);
                int32_t d1 = dot4(w10.x, xa.x);
                d1 = dot4(w10.y, xa.y, d1); d1 = dot4(w10.z, xa.z, d1); d1 = dot4(w10.w, xa.w, d1);
                d1 = dot4(w11.x, xb.x, d1); d1 = dot4(w11.y, xb.y, d1);
                d1 = dot4(w11.z, xb.z, d1); d1 = dot4(w11.w, xb.w, d1);
                a0 = fmaf(static_cast<float>(d0), f16(static_cast<uint16_t>(q0)) * xd, a0);
                a1 = fmaf(static_cast<float>(d1), f16(static_cast<uint16_t>(q1)) * xd, a1);
            }
            a0 = warp32_sum(a0); a1 = warp32_sum(a1);
            if (sub == 0u) {
                float bv = s_bv[hw], bv2 = s_bv[8u + hw];
                uint32_t bi = s_bi[hw], bi2 = s_bi[8u + hw];
                VJ_TOP2_ADD(a0, r0, bv, bv2, bi, bi2);
                VJ_TOP2_ADD(a1, r0 + 1u, bv, bv2, bi, bi2);
                s_bv[hw] = bv; s_bv[8u + hw] = bv2;
                s_bi[hw] = bi; s_bi[8u + hw] = bi2;
            }
        }
        if (full != vocab && wg == 0u && (fresh_tid() >> 5) == 0u) {
            const uint32_t tid_t = fresh_tid();
            const uint32_t sub_t = tid_t & 31u;
            uint32_t roff_t = full * stride;
            for (uint32_t r = full; r < vocab; ++r, roff_t += stride) {
                float a = 0.0f;
                for (uint32_t b = sub_t; b < nb; b += 32u) {
                    const uint32_t v = roff_t + (b << 5);
                    const uint4 w00 = mubuf_x4_nt(sw0, v);
                    const uint4 w01 = mubuf_x4_nt(sw0, v + 16u);
                    const uint32_t q0 = mubuf_u16(ss0, v >> 4);
                    const uint4 xa = xs.a[b];
                    const uint4 xb = xs.b[b];
                    const float xd = s_xd[b];
                    int32_t d0 = dot4(w00.x, xa.x);
                    d0 = dot4(w00.y, xa.y, d0); d0 = dot4(w00.z, xa.z, d0); d0 = dot4(w00.w, xa.w, d0);
                    d0 = dot4(w01.x, xb.x, d0); d0 = dot4(w01.y, xb.y, d0);
                    d0 = dot4(w01.z, xb.z, d0); d0 = dot4(w01.w, xb.w, d0);
                    a = fmaf(static_cast<float>(d0), f16(static_cast<uint16_t>(q0)) * xd, a);
                }
                a = warp32_sum(a);
                if (sub_t == 0u) {
                    float bv = s_bv[0], bv2 = s_bv[8];
                    uint32_t bi = s_bi[0], bi2 = s_bi[8];
                    VJ_TOP2_ADD(a, r, bv, bv2, bi, bi2);
                    s_bv[0] = bv; s_bv[8] = bv2; s_bi[0] = bi; s_bi[8] = bi2;
                }
            }
        }
    }
    __syncthreads();
    const uint32_t tid_m = fresh_tid();
    if (tid_m == 0u) {
        float gv = -INFINITY, gv2 = -INFINITY;
        uint32_t gi = 0xffffffffu, gi2 = 0xffffffffu;
        for (uint32_t k = 0u; k < 16u; ++k) {
            const float cv = s_bv[k];
            const uint32_t ci = s_bi[k];
            if (ci == 0xffffffffu) continue;
            if (cv > gv || (cv == gv && ci < gi)) { gv2 = gv; gi2 = gi; gv = cv; gi = ci; }
            else if (ci != gi && (cv > gv2 || (cv == gv2 && ci < gi2))) { gv2 = cv; gi2 = ci; }
        }
        const uint32_t grow0 = d->row0;
        g_st_f32(as_gptr<float>(d->part_val) + wg, gv);
        g_st_u32(as_gptr<uint32_t>(d->part_idx) + wg, (gi == 0xffffffffu) ? 0xffffffffu : (gi + grow0));
        g_st_f32(as_gptr<float>(d->part_val) + nwg + wg, gv2);
        g_st_u32(as_gptr<uint32_t>(d->part_idx) + nwg + wg, (gi2 == 0xffffffffu) ? 0xffffffffu : (gi2 + grow0));
    }
    if (!bar_glc(d->bar_base, 3u, nwg, sense, status)) return;

    const uint32_t tid_e = fresh_tid();
    const uint32_t lane_e = tid_e & 63u;
    const uint32_t wave_e = tid_e >> 6;
    // Fold x into the residual row once, after every WG has finished reading it (ArResRmsQ8's side effect).
    if (wg == 0u) {
        for (uint32_t i = tid_e; i < cols; i += kThreads) rp[i] = xp[i] + rp[i];
    }

    if (wg == 0u) {
        const __amdgpu_buffer_rsrc_t srd_pv = make_srd(d->part_val);
        const __amdgpu_buffer_rsrc_t srd_pi = make_srd(d->part_idx);
        float tv = -INFINITY, tv2 = -INFINITY;
        uint32_t ti = 0xffffffffu, ti2 = 0xffffffffu;
        const uint32_t n2 = nwg * 2u;
        for (uint32_t i = tid_e; i < n2; i += kThreads) {
            const float v = __uint_as_float(mubuf_u32_glc(srd_pv, i << 2));
            const uint32_t idx = mubuf_u32_glc(srd_pi, i << 2);
            if (idx == 0xffffffffu) continue;
            if (v > tv || (v == tv && idx < ti)) { tv2 = tv; ti2 = ti; tv = v; ti = idx; }
            else if (idx != ti && (v > tv2 || (v == tv2 && idx < ti2))) { tv2 = v; ti2 = idx; }
        }
        VJ_ARGMAX_MERGE(tv, tv2, ti, ti2, shfl_xor32_f(tv, lane_e), shfl_xor32_f(tv2, lane_e),
                        shfl_xor32_u(ti, lane_e), shfl_xor32_u(ti2, lane_e));
        VJ_ARGMAX_MERGE(tv, tv2, ti, ti2, swz32<0x401F>(tv), swz32<0x401F>(tv2),
                        swz32u<0x401F>(ti), swz32u<0x401F>(ti2));
        VJ_ARGMAX_MERGE(tv, tv2, ti, ti2, swz32<0x201F>(tv), swz32<0x201F>(tv2),
                        swz32u<0x201F>(ti), swz32u<0x201F>(ti2));
        VJ_ARGMAX_MERGE(tv, tv2, ti, ti2, swz32<0x101F>(tv), swz32<0x101F>(tv2),
                        swz32u<0x101F>(ti), swz32u<0x101F>(ti2));
        VJ_ARGMAX_MERGE(tv, tv2, ti, ti2, swz32<0x081F>(tv), swz32<0x081F>(tv2),
                        swz32u<0x081F>(ti), swz32u<0x081F>(ti2));
        VJ_ARGMAX_MERGE(tv, tv2, ti, ti2, swz32<0x041F>(tv), swz32<0x041F>(tv2),
                        swz32u<0x041F>(ti), swz32u<0x041F>(ti2));
        if (lane_e == 0u) { s_bv[wave_e] = tv; s_bi[wave_e] = ti; s_bv[4u + wave_e] = tv2; s_bi[4u + wave_e] = ti2; }
        __syncthreads();
        if (tid_e == 0u) {
            float gv = -INFINITY, gv2 = -INFINITY;
            uint32_t gi = 0xffffffffu, gi2 = 0xffffffffu;
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float cv = s_bv[w];
                const uint32_t ci = s_bi[w];
                if (ci == 0xffffffffu) continue;
                if (cv > gv || (cv == gv && ci < gi)) { gv2 = gv; gi2 = gi; gv = cv; gi = ci; }
                else if (ci != gi && (cv > gv2 || (cv == gv2 && ci < gi2))) { gv2 = cv; gi2 = ci; }
            }
            if (d->tp_n > 1u && d->peer_pair[d->me] != 0ull && d->peer_flag[d->me] != 0ull) {
                const uint32_t ep = (sense_in >> 2) ? (sense_in >> 2) : 1u;
                const uint32_t bank = (ep & 1u) * (d->tp_n * 2u);
                const uint32_t me = d->me;
                for (uint32_t c = 0u; c < d->tp_n; ++c) {
                    const uint64_t dstva = d->peer_pair[c] + static_cast<uint64_t>(bank + me * 2u) * 8ull;
                    g_st_u128(dstva, __float_as_uint(gv), gi, __float_as_uint(gv2), gi2);
                }
                vegajet::vmar::ar_fence_system();
                for (uint32_t c = 0u; c < d->tp_n; ++c) {
                    g_st_u32(as_gptr<uint32_t>(d->peer_flag[c]) + me, ep);
                }
                constexpr uint64_t kTimeoutTicks = 200000000ULL;
                const uint64_t t0 = vegajet::vmar::ar_clock();
                bool ok = true;
                for (uint32_t c = 0u; c < d->tp_n && ok; ++c) {
                    const uint64_t fva = d->peer_flag[me] + static_cast<uint64_t>(c) * 4ull;
                    for (uint32_t spin = 0u; static_cast<int32_t>(g_ld_rx_u32(fva) - ep) < 0; ++spin) {
                        if ((vegajet::vmar::ar_clock() - t0) >= kTimeoutTicks || vegajet::vmar::ar_spin_abort(status, spin)) {
                            vegajet::vmar::ar_note_site(status, vegajet::vmar::kSiteHeadPeer, c, ep);
                            ok = false; break;
                        }
                        vegajet::vmar::ar_pause();
                    }
                }
                if (!ok) {
                    if (status) {
                        GPtr<uint32_t> sp = as_gptr<uint32_t>(reinterpret_cast<uint64_t>(status));
                        asm volatile("global_atomic_or %0, %1, off\n\ts_waitcnt vmcnt(0)\n" :: "v"(sp), "v"(2u) : "memory");
                    }
                    return;
                }
                asm volatile("buffer_wbinvl1_vol" ::: "memory");
                vegajet::vmar::ar_fence_system();
                const uint64_t rxva = d->peer_pair[me] + static_cast<uint64_t>(bank) * 8ull;
                float best_v = -INFINITY, best_v2 = -INFINITY;
                uint32_t best_i = 0xffffffffu, best_i2 = 0xffffffffu;
                for (uint32_t c = 0u; c < d->tp_n * 2u; ++c) {
                    const uint32_t vb = g_ld_rx_u32(rxva + static_cast<uint64_t>(c) * 8ull);
                    const uint32_t ib = g_ld_rx_u32(rxva + static_cast<uint64_t>(c) * 8ull + 4ull);
                    const float pv = __uint_as_float(vb);
                    if (ib == 0xffffffffu) continue;
                    if (pv > best_v || (pv == best_v && ib < best_i)) { best_v2 = best_v; best_i2 = best_i; best_v = pv; best_i = ib; }
                    else if (ib != best_i && (pv > best_v2 || (pv == best_v2 && ib < best_i2))) { best_v2 = pv; best_i2 = ib; }
                }
                gv = best_v; gi = best_i;
                gv2 = best_v2; gi2 = best_i2;
            }
            g_st_u32(as_gptr<uint32_t>(d->out_next), gi);
            g_st_u32(as_gptr<uint32_t>(d->out_next + 40ull), 0x564A5032u);  // IoBlock::reserved[8] confidence magic
            g_st_f32(as_gptr<float>(d->out_next + 44ull), gv2);             // IoBlock::reserved[9] top-2 logit
            g_st_u32(as_gptr<uint32_t>(d->out_next + 48ull), gi2);
            g_st_f32(as_gptr<float>(d->out_next + 52ull), gv);
        }
    }
    (void)sense_in;
}

extern "C" __global__ __launch_bounds__(kThreads, 7)
void vj_ling_head_straight_q8(const HeadStraightDesc* __restrict__ d, uint32_t /*pos_in*/, uint32_t sense_in,
                              uint32_t* __restrict__ status) {
    ling_head_body<false>(d, sense_in, status);
}

// Opt-in W4 decode variant (selected by the host only when the head emits GemvQ4A8 / VEGAJET_GENESIS_LMHEAD_W4=1).
extern "C" __global__ __launch_bounds__(kThreads, 7)
void vj_ling_head_straight_w4(const HeadStraightDesc* __restrict__ d, uint32_t /*pos_in*/, uint32_t sense_in,
                              uint32_t* __restrict__ status) {
    ling_head_body<true>(d, sense_in, status);
}
