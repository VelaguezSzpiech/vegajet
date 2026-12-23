// SPDX-License-Identifier: AGPL-3.0-only
// Separated M <= 4 (<= 12 KiB LDS) and M = 5..6 speculative-verify kernels for gfx906.
//
// Two template instantiations live in this source:
//   MAXM = 4 : vj_verify_gu_m4   / vj_verify_down_m4   (LDS <= 12288 B)
//   MAXM = 6 : vj_verify_gu_m6   / vj_verify_down_m6   (separate code object, higher LDS ceiling)
// Build with -DVJ_VERIFY_MAXM=4 or -DVJ_VERIFY_MAXM=6 for two independent .hsaco files.  Without the macro
// both instantiations are emitted (useful for a single CPU/syntax build).
//
// Kernels:
//   gu   : old k=7 activation -> routed VJ_Q3_DOT8 (b96 + b32 meta) / shared VJ_Q4_DOT8 (b128 + b16 meta).
//          Wave-ballot union of the M*6 routed expert pairs; the shared slot is the last union slot.
//          VEGAJET_DS41_TOPP negative (inactive) expert ids are excluded from the union and get a zero output
//          block; VJ_DS41_K7_FUSE_Q=1 (VerifyGuMArgs.flags & kVerifyGuInputFp32) quantises raw fp32 fr
//          directly into the staging LDS, mirroring vj_ds41_k7_gu_fused.
//          1024 threads = 32 half-waves, each owning one output row and sweeping K = 5120 in five 1024-element
//          chunks.  All M tokens' chunk activations are staged once in LDS as padded 48 B blocks (32 B
//          pre-permuted codec bytes + f32 scale + i32 sum), and each 32-lane half-wave issues one full
//          contiguous 384 B Q3 / 512 B W4 stripe per chunk (the v8 k7_gu geometry).  Each union slot loads
//          a weight block once and dots every owning token's resident activation.  LDS = M * 1728 B.
//          Activation is silu(min(g, L)) * clamp(u, -L, L); Q8 quantise writes eaq/eas/easum per (token, slot),
//          pre-permuted for the consumer's codec (stripe for slots 0..5, nibble for slot 6).
//   down : 59 work-groups, each owning 88 rows for ALL M tokens and one BAR0 flag.  LDS is float
//          ed[MAXM][7][88] (9856 B at MAXM=4, 14784 B at MAXM=6); VEGAJET_DS41_TOPP inactive slots
//          (id<0 or weight==0) are skipped and contribute exact zero.  Optional per-token hc_post coefficients
//          (post[4] + comb[16] per token = MAXM*80 B) and no activation staging. Both variants use 8 rows x
//          8 K-lanes per wave. M6 streams each K stripe once for all owning tokens (<=48 VGPR); M4 pins
//          waves to row strips and streams one token at a time (<=40 VGPR), retaining the same union and
//          reduction order. The epilogue publishes flags through
//          direct_push_3/publish_and_wait, which drains every wave's vmcnt stores and runs
//          `s_waitcnt vmcnt(0); __threadfence_system();` before the BAR0 UC flag store.
//          The epilogue uses the shared direct_push_3/push_pair_3/publish_and_wait contract with the flattened
//          ArTileDesc (ar.rows = M*5120, ar.tile_rows >= 512 -> 40/60 tiles <= 64 flags) and the token-separated
//          FP16 receive layout bank*n*M*stride + me*M*stride + m*row_stride + row.  Every reduced token row is
//          bit-identical to the same token run alone.  Optional fused VJ_DS41_K7_HC_POST=1 epilogue updates each
//          token's hc[4][dim] in place from its reduced fo + post[4] + comb[16] (matching vj_ds41_k7_down exactly).
//
// All model-specific quantities come from the kernarg structs; only the fixed gfx906 verify geometry
// (hidden 5120, per-rank intermediate 768, 6 routed slots + 1 shared, 88-row tile) is compiled in.
#ifndef VJ_VERIFY_M_HIP
#define VJ_VERIFY_M_HIP

#include <stdint.h>
#include <stddef.h>
#include <math.h>

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define VJ_V_HD __host__ __device__ __forceinline__
#define VJ_V_DEV __device__ __forceinline__
#else
#define VJ_V_HD inline
#endif

#include "ops/kernels/vj_vm_ar.hpp"
#include "ops/kernels/vj_coprune.hpp"
#if defined(__HIP__) || defined(__HIPCC__)
#include "ops/kernels/vj_bar0_direct_push.hiph"
#endif

namespace vjverify {

using ArTileDesc = vegajet::vmar::ArTileDesc;

constexpr uint32_t kVerifySlots = 7u;
constexpr uint32_t kVerifyRouted = 6u;
constexpr uint32_t kVerifyDim = 5120u;
constexpr uint32_t kVerifyInter = 768u;
constexpr uint32_t kVerifyTileRows = 88u;
// K = 5120 is streamed in five 1024-element chunks (32 blocks of 32).  A 32-lane half-wave then owns
// exactly one weight block per lane per chunk: one contiguous 384 B (Q3) / 512 B (W4) stripe per row,
// matching the proven v8 k7_gu geometry.
constexpr uint32_t kVerifyChunk = 1024u;
constexpr uint32_t kVerifyChunks = 5u;
constexpr uint32_t kVerifyChunkBlocks = kVerifyChunk / 32u;       // 32
constexpr uint32_t kVerifyBlockWords = 12u;                       // 32 B codes + f32 scale + i32 sum + 8 B pad
constexpr uint32_t kVerifyOutBlocks = kVerifyInter / 32u;         // 24
constexpr uint32_t kVerifyDownBlocks = kVerifyInter / 32u;        // 24
constexpr uint32_t kVerifyGuThreads = 1024u;                      // 32 half-waves, one output row each

// LDS accounting (the M <= 4 object must never cross 12288 B):
//   gu   : M * (32 blocks * 12 words * 4 B padded activation packs + 32*4 output values)
//          + 16 wave64 slot-bit words per token: 16 * M * 4
//        = M * (1536 + 128 + 64) = M * 1728
//   down : M * 7 * 88 * 4 = M * 2464
//          + optional hc_post coefficient staging: M * (4 post + 16 comb) * 4 = M * 80
//          + the 4 B publish_and_wait verdict word
constexpr uint32_t verify_gu_lds_bytes(uint32_t M) {
    return M * (kVerifyChunkBlocks * kVerifyBlockWords * 4u + 32u * 4u) + 16u * M * 4u;
}
constexpr uint32_t verify_down_lds_bytes(uint32_t M) { return M * kVerifySlots * kVerifyTileRows * 4u; }
constexpr uint32_t verify_down_hc_lds_bytes(uint32_t M) { return M * (4u + 16u) * 4u; }
constexpr uint32_t verify_down_total_lds_bytes(uint32_t M) {
    return verify_down_lds_bytes(M) + verify_down_hc_lds_bytes(M) + 4u;
}
static_assert(verify_gu_lds_bytes(4u) == 6912u && verify_gu_lds_bytes(6u) == 10368u,
              "padded verify gu LDS table");
// LuckySpec CoPrune adds only the persistent per-token renorm factor table (M floats) on top of these tables;
// the selector workspace (<= 3168 B) is overlaid on s_pack (gu) / s_ed (down) before first use, so it does
// not grow the code-object LDS ceiling.
constexpr uint32_t verify_coprune_lds_bytes(uint32_t M) { return M * 4u; }

struct VerifyM4ExpertSlots { int32_t id; uint32_t first, mask; };
inline constexpr uint32_t kVerifyM4Pairs = 4u * kVerifyRouted;
inline constexpr uint32_t kVerifyM4ScheduleLdsBytes =
    kVerifyM4Pairs * (sizeof(VerifyM4ExpertSlots) + sizeof(int32_t)) + sizeof(uint32_t);

// The caller passes the active (possibly CoPruned) pair IDs, with -1 for
// inactive slots. Compact by first appearance without losing duplicate slots.
VJ_V_HD uint32_t verify_m4_expert_schedule(const int32_t* ids, uint32_t np, VerifyM4ExpertSlots* slots) {
    uint32_t n = 0;
    for (uint32_t j = 0; j < np; ++j) {
        const int32_t id = ids[j];
        if (id < 0) continue;
        uint32_t u = 0;
        while (u < n && slots[u].id != id) ++u;
        if (u == n) {
            slots[u] = {id, 0xFFFu, 0u};
            ++n;
        }
        const uint32_t shift = 3u * (j / kVerifyRouted);
        if (((slots[u].first >> shift) & 7u) == 7u)
            slots[u].first ^= (7u ^ (j % kVerifyRouted)) << shift;
        slots[u].mask |= 1u << j;
    }
    return n;
}

static_assert(verify_gu_lds_bytes(4u) + verify_coprune_lds_bytes(4u) <= 12288u, "M<=4 gate/up LDS <= 12 KiB");
static_assert(verify_down_total_lds_bytes(4u) + verify_coprune_lds_bytes(4u) + kVerifyM4ScheduleLdsBytes <= 12288u,
              "M<=4 down LDS including hc_post staging, verdict word and expert schedule <= 12 KiB");
static_assert(verify_gu_lds_bytes(6u) + verify_coprune_lds_bytes(6u) < 16128u, "M=6 gate/up below the 16.1 KiB LDS cliff");
static_assert(verify_down_total_lds_bytes(6u) + verify_coprune_lds_bytes(6u) < 15667u,
              "M=6 down including hc_post staging below the 16.1 KiB LDS cliff and test ceiling");
static_assert(verify_down_lds_bytes(4u) == 9856u && verify_down_lds_bytes(6u) == 14784u, "spec LDS table");
static_assert(verify_down_total_lds_bytes(4u) == 10180u && verify_down_total_lds_bytes(6u) == 15268u,
              "hc_post verify down LDS table");
static_assert(sizeof(vjcoprune::Workspace) <= sizeof(uint32_t) * 4u * kVerifyChunkBlocks * kVerifyBlockWords,
              "CoPrune workspace fits the m4 gu s_pack overlay");

VJ_V_HD uint32_t verify_gu_grid(uint32_t M) { return (M * kVerifyRouted + 1u) * kVerifyOutBlocks; }
VJ_V_HD uint32_t verify_down_grid() { return (kVerifyDim + kVerifyTileRows - 1u) / kVerifyTileRows; }  // 59
// Smallest 256-row-aligned descriptor tile that keeps ar_tiles(M*5120 / tile_rows) <= 64 while staying >= 512.
VJ_V_HD uint32_t verify_down_descriptor_tile_rows(uint32_t M) { return M > 6 ? 1024u : 512u; }

// VerifyGuMArgs.flags bit (VJ_DS41_K7_FUSE_Q=1): xq holds the raw fp32 [M][dim] fr image; the gu kernel
// quantises each 32-element block in its LDS staging prologue, exactly like vj_ds41_k7_gu_fused. xs / xsum
// are unread in this mode (they may be zero).
inline constexpr uint32_t kVerifyGuInputFp32 = 1u << 0;

struct alignas(16) VerifyGuMArgs {
    uint64_t gate_img, up_img;       // routed Q3 row-interleaved images (codes then meta), expert 0
    uint64_t expert_stride;          // bytes between experts
    uint64_t sh_gate_img, sh_up_img; // shared W4 row-interleaved images
    uint64_t xq, xs, xsum;           // [M][dim] i8 (or fp32 with flags & kVerifyGuInputFp32), scales, sums
    uint64_t idx;                    // i32 [M*6], pair p = m*6 + s
    uint64_t eaq, eas, easum;        // out [M][7][inter] permuted i8, [M][7][inter/32] f32 / i32
    uint64_t status;
    uint32_t M, dim, inter, q3_stride, w4_stride, experts;
    float swiglu_limit;
    uint32_t flags;
    // AcceptMoE (VJ_DS41_ACCEPTMOE=1): f32[M] per-token commitment weights w_m = prod_{j<m} p_j.
    uint64_t commit;
    // LuckySpec CoPrune / AcceptMoE (Verify ONLY, opt-in): router weights paired with idx and selector knobs.
    // coprune_flags bit0 arms CoPrune, bit1 arms AcceptMoE; kmin/max_unique/wmin are the metadata-driven parameters
    // (AcceptMoE stores beta in coprune_wmin).
    uint64_t w;                      // f32 [M*6], normalized and route-scaled per pair
    uint32_t coprune_flags, coprune_kmin, coprune_max_unique;
    float coprune_wmin;
};
static_assert(sizeof(VerifyGuMArgs) == 176 && offsetof(VerifyGuMArgs, M) == 104 &&
              offsetof(VerifyGuMArgs, status) == 96 && offsetof(VerifyGuMArgs, flags) == 132 &&
              offsetof(VerifyGuMArgs, commit) == 136 && offsetof(VerifyGuMArgs, w) == 144 &&
              offsetof(VerifyGuMArgs, coprune_flags) == 152 && offsetof(VerifyGuMArgs, coprune_wmin) == 164,
              "VerifyGuMArgs ABI");
inline constexpr const char* kVjVerifyGuM4Symbol = "vj_verify_gu_m4";
inline constexpr uint32_t kVjVerifyGuM4KernargBytes = 176;
inline constexpr const char* kVjVerifyGuM6Symbol = "vj_verify_gu_m6";
inline constexpr uint32_t kVjVerifyGuM6KernargBytes = 176;

struct alignas(16) VerifyDownMArgs {
    uint64_t down_img, expert_stride, sh_down_img;
    uint64_t eaq, eas, easum, idx, w; // w: f32 [M*6], normalized and route-scaled per pair
    uint64_t status;
    uint32_t M, dim, inter, q3_stride, w4_stride, experts;
    ArTileDesc ar;                    // ar.rows = M*dim, ar.tile_rows >= 512, row_stride = M*dim
    // Optional VJ_DS41_K7_HC_POST=1 epilogue (all zero when off): token m's hc f32 [4][dim] at
    // hc + m*(16*dim) is updated in place from its fo + post[4] (at post + m*16) + comb[16] (at comb + m*64).
    uint64_t hc, post, comb;
    // LuckySpec CoPrune (Verify ONLY, opt-in): same selector knobs and admission as VerifyGuMArgs.  w above is
    // the shared original router weight table; the kernel applies Eq. 6 renorm locally per token.
    uint32_t coprune_flags, coprune_kmin, coprune_max_unique;
    float coprune_wmin;
    uint64_t commit;                  // AcceptMoE f32[M] commitment weights (fits existing tail padding)
};
static_assert(sizeof(VerifyDownMArgs) == 272 && offsetof(VerifyDownMArgs, M) == 72 &&
              offsetof(VerifyDownMArgs, ar) == 96 && offsetof(VerifyDownMArgs, hc) == 224 &&
              offsetof(VerifyDownMArgs, coprune_flags) == 248 && offsetof(VerifyDownMArgs, coprune_wmin) == 260 &&
              offsetof(VerifyDownMArgs, commit) == 264,
              "VerifyDownMArgs ABI");
inline constexpr const char* kVjVerifyDownM4Symbol = "vj_verify_down_m4";
inline constexpr uint32_t kVjVerifyDownM4KernargBytes = 272;
inline constexpr const char* kVjVerifyDownM6Symbol = "vj_verify_down_m6";
inline constexpr uint32_t kVjVerifyDownM6KernargBytes = 272;

// ------------------------------------------------------------------------------------------------
// Host + device shared codec / activation / combine / wire math
// ------------------------------------------------------------------------------------------------
VJ_V_HD uint32_t vbfi(uint32_t m, uint32_t a, uint32_t b) { return (m & a) | (~m & b); }

// VJ_Q3_DOT8 block (12 B -> 8 stripe words, four unsigned codes per word, element order of xq_native).
VJ_V_HD void q3_lanes(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t s[8]) {
    const uint32_t M = 0x33333333u, F = 0x07070707u;
    const uint32_t p = vbfi(M, w0, w2 << 2);
    const uint32_t q = vbfi(M, w0 >> 2, w2 << 1);
    const uint32_t a = vbfi(M, w1, w2);
    const uint32_t b = vbfi(M, w1 >> 2, w2 >> 1);
    s[0] = p & F;
    s[1] = q & F;
    s[2] = (p >> 4) & F;
    s[3] = (q >> 4) & F;
    s[4] = a & F;
    s[5] = b & F;
    s[6] = (a >> 4) & F;
    s[7] = (b >> 4) & F;
}

VJ_V_HD uint32_t q3_code(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t e) {
    const uint32_t lo = (e < 16u) ? ((w0 >> (2u * e)) & 3u) : ((w1 >> (2u * (e - 16u))) & 3u);
    const uint32_t hi = (w2 >> (4u * ((e & 15u) >> 1) + 2u * (e >> 4) + (e & 1u))) & 1u;
    return lo | (hi << 2);
}
VJ_V_HD uint32_t q3_elem(uint32_t j, uint32_t k) {
    return (j & 3u) + (j >= 4u ? 16u : 0u) + 4u * k;
}
VJ_V_HD uint32_t q4_elem(uint32_t j, uint32_t k) {
    return 8u * (j >> 1) + (j & 1u) + 2u * k;
}
VJ_V_HD uint32_t perm_stripe(uint32_t e) {
    const uint32_t j = (e & 3u) + 4u * (e >> 4);
    const uint32_t k = (e & 15u) >> 2;
    return 4u * j + k;
}
VJ_V_HD uint32_t perm_nibble(uint32_t e) {
    const uint32_t j = 2u * (e >> 3) + (e & 1u);
    const uint32_t k = (e >> 1) & 3u;
    return 4u * j + k;
}

VJ_V_HD int32_t q4_code(uint32_t word, uint32_t e) {
    const uint32_t nib = (word >> (4u * (e & 7u))) & 0xFu;
    return (nib >= 8u) ? static_cast<int32_t>(nib) - 16 : static_cast<int32_t>(nib);
}
VJ_V_HD void q4_codes(const uint32_t w[4], int8_t out[32]) {
    for (uint32_t u = 0; u < 4u; ++u)
        for (uint32_t k = 0; k < 8u; ++k) out[u * 8u + k] = static_cast<int8_t>(q4_code(w[u], k));
}

VJ_V_HD float vswiglu(float g, float u, float limit) {
    const float gc = (g < limit) ? g : limit;
    const float uc = (u > limit) ? limit : ((u < -limit) ? -limit : u);
#if defined(__HIP_DEVICE_COMPILE__)
    return (gc / (1.0f + __expf(-gc))) * uc;
#else
    return (gc / (1.0f + expf(-gc))) * uc;
#endif
}

VJ_V_HD int32_t q8_round(float v, float inv) {
#if defined(__HIP_DEVICE_COMPILE__)
    int32_t q = __float2int_rn(v * inv);
#else
    int32_t q = static_cast<int32_t>(nearbyintf(v * inv));
#endif
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}
VJ_V_HD float q8_scale(float mx) { return mx * (1.0f / 127.0f); }
VJ_V_HD float q8_inv(float mx) { return (mx > 0.0f) ? (127.0f / mx) : 0.0f; }

VJ_V_HD float combine7(float s0, float s1, float s2, float s3, float s4, float s5, float s6) {
    float s = s0;
    s += s1;
    s += s2;
    s += s3;
    s += s4;
    s += s5;
    s += s6;
    return s;
}

// Exact same left-associative expression as vj_ds41_k7_moe.hip's k7_hc_post_elem (VJ_DS41_K7_HC_POST=1).
VJ_V_HD float hc_post_elem(float f, float r0, float r1, float r2, float r3,
                           float post_k, float c0, float c1, float c2, float c3) {
    float s = c0 * r0;
    s += c1 * r1;
    s += c2 * r2;
    s += c3 * r3;
    return post_k * f + s;
}

VJ_V_HD float f16_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((frac & 0x400u) == 0u) {
                frac <<= 1;
                --exp;
            }
            frac &= 0x3FFu;
            bits = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out;
    __builtin_memcpy(&out, &bits, 4);
    return out;
#endif
}

VJ_V_HD uint16_t f32_to_f16(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half_as_ushort(__float2half_rn(f));
#else
    uint32_t x;
    __builtin_memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    if ((x & 0x7F800000u) == 0x7F800000u)
        return static_cast<uint16_t>(sign | 0x7C00u | ((x & 0x7FFFFFu) ? 0x200u : 0u));
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t r = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return static_cast<uint16_t>(sign | r);
    }
    uint32_t r = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    if (r >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | r);
#endif
}

VJ_V_HD uint32_t pack_pair_f16(float v_even, float v_odd) {
    return static_cast<uint32_t>(f32_to_f16(v_even)) |
           (static_cast<uint32_t>(f32_to_f16(v_odd)) << 16);
}
// Token-separated receive word index, in 32-bit words.  `half` is the number of row pairs per card
// (= M * dim / 2); `row_even` is the row inside the token (token stride handled by `token`).
VJ_V_HD uint64_t rx_word_index_m(uint32_t epoch, uint32_t n, uint32_t half, uint32_t me, uint32_t token,
                                 uint32_t dim, uint32_t row_even) {
    return static_cast<uint64_t>(epoch & 1u) * n * half + static_cast<uint64_t>(me) * half +
           static_cast<uint64_t>(token) * (dim >> 1) + (row_even >> 1);
}
// One half (0 even, 1 odd) of a FP16-wire row pair, cards summed in order 0, 1, 2.
VJ_V_HD float wire_reduce3(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t hi_half) {
    const uint32_t sh = hi_half ? 16u : 0u;
    const float a = f16_to_f32(static_cast<uint16_t>((w0 >> sh) & 0xFFFFu));
    const float b = f16_to_f32(static_cast<uint16_t>((w1 >> sh) & 0xFFFFu));
    const float c = f16_to_f32(static_cast<uint16_t>((w2 >> sh) & 0xFFFFu));
    return (a + b) + c;
}

}  // namespace vjverify

// ================================================================================================
// gfx906 device code
// ================================================================================================
#if defined(__HIP__) || defined(__HIPCC__)

namespace vjverify {
namespace dev {

using vegajet::vmar::ArTileDesc;
using vegajet::vmar::ar_row_stride;

template <typename T>
using GPtr = T __attribute__((address_space(1)))*;

template <typename T>
VJ_V_DEV GPtr<T> gptr(uint64_t va) { return reinterpret_cast<GPtr<T>>(va); }

VJ_V_DEV uint64_t uniform_u64(uint64_t v) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    return (static_cast<uint64_t>(hi) << 32) | lo;
}
// Bit-cast copy of a wave-uniform float: preserves fractional values < 1 (unlike float -> int -> float).
VJ_V_DEV float uniform_f32(float v) {
    return __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(v)));
}
VJ_V_DEV __amdgpu_buffer_rsrc_t make_srd(uint64_t base) {
    const uint64_t u = uniform_u64(base);
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF,
                                             0x00027000);
}

typedef uint32_t u32x3 __attribute__((ext_vector_type(3)));

template <uint32_t kAux>
VJ_V_DEV u32x3 ld_b96(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_bit_cast(u32x3, __builtin_amdgcn_raw_buffer_load_b96(r, off, 0u, kAux));
}
template <uint32_t kAux>
VJ_V_DEV uint4 ld_b128(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, kAux));
}
template <uint32_t kAux>
VJ_V_DEV uint32_t ld_b32(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0u, kAux);
}
template <uint32_t kAux>
VJ_V_DEV uint32_t ld_b16(__amdgpu_buffer_rsrc_t r, uint32_t off) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0u, kAux);
}

VJ_V_DEV int32_t sdot4(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
VJ_V_DEV int32_t dot_q3(uint32_t w0, uint32_t w1, uint32_t w2, const uint4 xa, const uint4 xb) {
    uint32_t s[8];
    q3_lanes(w0, w1, w2, s);
    int32_t d = sdot4(s[0], xa.x, 0);
    d = sdot4(s[1], xa.y, d);
    d = sdot4(s[2], xa.z, d);
    d = sdot4(s[3], xa.w, d);
    d = sdot4(s[4], xb.x, d);
    d = sdot4(s[5], xb.y, d);
    d = sdot4(s[6], xb.z, d);
    d = sdot4(s[7], xb.w, d);
    return d;
}
// XOR-8 biased nibble dot: dot(c,x) = dot(c+8,x) - 8*sum(x), unsigned nibble bytes, no sign extension.
VJ_V_DEV int32_t dot_q4_bias(const uint4 w, const uint4 xa, const uint4 xb) {
    const uint32_t x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
    const uint32_t x2 = w.z ^ 0x88888888u, x3 = w.w ^ 0x88888888u;
    int32_t d = sdot4(x0 & 0x0F0F0F0Fu, xa.x, 0);
    d = sdot4((x0 >> 4) & 0x0F0F0F0Fu, xa.y, d);
    d = sdot4(x1 & 0x0F0F0F0Fu, xa.z, d);
    d = sdot4((x1 >> 4) & 0x0F0F0F0Fu, xa.w, d);
    d = sdot4(x2 & 0x0F0F0F0Fu, xb.x, d);
    d = sdot4((x2 >> 4) & 0x0F0F0F0Fu, xb.y, d);
    d = sdot4(x3 & 0x0F0F0F0Fu, xb.z, d);
    d = sdot4((x3 >> 4) & 0x0F0F0F0Fu, xb.w, d);
    return d;
}

// Half-dot forms (same as vj_ds41_k7_moe.hip): consume one 16 B activation vector at a time so the two
// halves of a 32-byte block never have to be live in VGPRs together.
VJ_V_DEV int32_t dot_q3_lo(uint32_t w0, uint32_t w2, const uint4 xa) {
    const uint32_t M = 0x33333333u, F = 0x07070707u;
    const uint32_t p = vbfi(M, w0, w2 << 2);
    const uint32_t q = vbfi(M, w0 >> 2, w2 << 1);
    int32_t d = sdot4(p & F, xa.x, 0);
    d = sdot4(q & F, xa.y, d);
    d = sdot4((p >> 4) & F, xa.z, d);
    d = sdot4((q >> 4) & F, xa.w, d);
    return d;
}
VJ_V_DEV int32_t dot_q3_hi(uint32_t w1, uint32_t w2, const uint4 xb, int32_t d) {
    const uint32_t M = 0x33333333u, F = 0x07070707u;
    const uint32_t a = vbfi(M, w1, w2);
    const uint32_t b = vbfi(M, w1 >> 2, w2 >> 1);
    d = sdot4(a & F, xb.x, d);
    d = sdot4(b & F, xb.y, d);
    d = sdot4((a >> 4) & F, xb.z, d);
    d = sdot4((b >> 4) & F, xb.w, d);
    return d;
}
VJ_V_DEV int32_t dot_q4_bias_lo(const uint4 w, const uint4 xa) {
    const uint32_t x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
    int32_t d = sdot4(x0 & 0x0F0F0F0Fu, xa.x, 0);
    d = sdot4((x0 >> 4) & 0x0F0F0F0Fu, xa.y, d);
    d = sdot4(x1 & 0x0F0F0F0Fu, xa.z, d);
    d = sdot4((x1 >> 4) & 0x0F0F0F0Fu, xa.w, d);
    return d;
}
VJ_V_DEV int32_t dot_q4_bias_hi(const uint4 w, const uint4 xb, int32_t d) {
    const uint32_t x2 = w.z ^ 0x88888888u, x3 = w.w ^ 0x88888888u;
    d = sdot4(x2 & 0x0F0F0F0Fu, xb.x, d);
    d = sdot4((x2 >> 4) & 0x0F0F0F0Fu, xb.y, d);
    d = sdot4(x3 & 0x0F0F0F0Fu, xb.z, d);
    d = sdot4((x3 >> 4) & 0x0F0F0F0Fu, xb.w, d);
    return d;
}

// Exact 32-lane reduction order: xor 16, xor 8, xor 4, xor 2, xor 1 (matches host sum32 off=16..1).
VJ_V_DEV float sum32(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x081F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x041F));
    return v;
}

// Exact 8-lane reduction order: xor 4, xor 2, xor 1 (matches host sum8 off=4,2,1 and M=1 k7 down/gu).
VJ_V_DEV float sum8(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    return v;
}
VJ_V_DEV float max32(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x081F)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x041F)));
    return v;
}
VJ_V_DEV int32_t sum32_i32(int32_t v) {
    v += __builtin_amdgcn_ds_swizzle(v, 0x401F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x201F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x101F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x081F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x041F);
    return v;
}
VJ_V_DEV uint32_t nt_load_u32(GPtr<const uint32_t> p) { return __builtin_nontemporal_load(p); }
VJ_V_DEV float ld_nt_f32(GPtr<const float> p) { return __builtin_nontemporal_load(p); }
VJ_V_DEV float h2f(uint32_t h) { return f16_to_f32(static_cast<uint16_t>(h & 0xFFFFu)); }

VJ_V_DEV void mark_status(uint64_t status_va) {
    if (status_va != 0ull) {
        GPtr<uint32_t> s = gptr<uint32_t>(status_va);
        atomicOr(s, 1u);
    }
}

// Compile-time token unroll for MAXM <= 6: keeps the per-token accumulators in VGPRs (never a local array).
#define VJ_VERIFY_TOK6(MAXM, ...)                                                           \
    do {                                                                                    \
        { constexpr uint32_t m = 0u; __VA_ARGS__ }                                          \
        if constexpr ((MAXM) > 1u) { constexpr uint32_t m = 1u; __VA_ARGS__ }               \
        if constexpr ((MAXM) > 2u) { constexpr uint32_t m = 2u; __VA_ARGS__ }               \
        if constexpr ((MAXM) > 3u) { constexpr uint32_t m = 3u; __VA_ARGS__ }               \
        if constexpr ((MAXM) > 4u) { constexpr uint32_t m = 4u; __VA_ARGS__ }               \
        if constexpr ((MAXM) > 5u) { constexpr uint32_t m = 5u; __VA_ARGS__ }               \
    } while (0)

// M4 keeps the output epilogue rolled to stay within its VGPR ceiling.
// M6 retains the original compile-time unroll.
#define VJ_GU_OUT_TOKENS(MAXM, ...)                          \
    if constexpr ((MAXM) == 4u) {                            \
        const auto quant_out = [&](uint32_t m) __VA_ARGS__;  \
        _Pragma("unroll 1")                                  \
        for (uint32_t m = 0; m < M; ++m) quant_out(m);        \
    } else {                                                \
        VJ_VERIFY_TOK6(MAXM, __VA_ARGS__);                    \
    }

// ------------------------------------------------------------------------------------------------
// Gate / up verify body (weight-major expert-union dedup + resident padded activation LDS)
// ------------------------------------------------------------------------------------------------
#define VJ_GU_ROW_SHARED(ACC)                                                                    \
    do {                                                                                         \
        const uint32_t roff = (oblk * 32u + half) * a.w4_stride;                                 \
        const uint32_t b = chunk * kVerifyChunkBlocks + lane32;                                  \
        const uint4 wv = ld_b128<3u>(rs, roff + b * 16u);                                        \
        const uint32_t meta = ld_b16<3u>(rs, roff + code_bytes_w4 + b * 2u);                     \
        const float sc = h2f(meta);                                                              \
        VJ_VERIFY_TOK6(MAXM, {                                                                   \
            if (m < M && s_slot[wave * MAXM + m] != 0u) {                                                   \
                const uint32_t pi = (m * kVerifyChunkBlocks + lane32) * kVerifyBlockWords;       \
                const uint4* sb4 = reinterpret_cast<const uint4*>(s_pack + pi);                   \
                int32_t dot = dot_q4_bias_lo(wv, sb4[0]);                                         \
                asm volatile("" ::: "memory");                                                   \
                dot = dot_q4_bias_hi(wv, sb4[1], dot);                                            \
                asm volatile("" ::: "memory");                                                   \
                const uint2 xm = *reinterpret_cast<const uint2*>(&s_pack[pi + 8u]);              \
                dot -= 8 * static_cast<int32_t>(xm.y);                                            \
                (ACC)[m] = fmaf(sc * __uint_as_float(xm.x), static_cast<float>(dot), (ACC)[m]);   \
            }                                                                                    \
        });                                                                                      \
    } while (0)

#define VJ_GU_ROW_ROUTED(ACC)                                                                    \
    do {                                                                                         \
        const uint32_t roff = (oblk * 32u + half) * a.q3_stride;                                 \
        const uint32_t b = chunk * kVerifyChunkBlocks + lane32;                                  \
        const u32x3 wv = ld_b96<3u>(rs, roff + b * 12u);                                         \
        const uint32_t meta = ld_b32<3u>(rs, roff + code_bytes_q3 + (b >> 1) * 4u);              \
        const float sc = h2f(meta & 0xFFFFu);                                                    \
        const float zp = h2f(meta >> 16);                                                        \
        VJ_VERIFY_TOK6(MAXM, {                                                                   \
            if (m < M && s_slot[wave * MAXM + m] != 0u) {                                                   \
                const uint32_t pi = (m * kVerifyChunkBlocks + lane32) * kVerifyBlockWords;       \
                const uint4* sb4 = reinterpret_cast<const uint4*>(s_pack + pi);                   \
                int32_t dot = dot_q3_lo(wv.x, wv.z, sb4[0]);                                      \
                asm volatile("" ::: "memory");                                                   \
                dot = dot_q3_hi(wv.y, wv.z, sb4[1], dot);                                         \
                asm volatile("" ::: "memory");                                                   \
                const uint2 xm = *reinterpret_cast<const uint2*>(&s_pack[pi + 8u]);              \
                (ACC)[m] = fmaf(sc * __uint_as_float(xm.x),                                       \
                                static_cast<float>(dot) -                                         \
                                    zp * static_cast<float>(static_cast<int32_t>(xm.y)),          \
                                (ACC)[m]);                                                        \
            }                                                                                    \
        });                                                                                      \
    } while (0)

template <uint32_t MAXM>
VJ_V_DEV void gu_body(const VerifyGuMArgs& a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane64 = tid & 63u;
    const uint32_t M = a.M;
    const uint32_t nblk_k = kVerifyDim >> 5;                       // 160
    const uint32_t code_bytes_q3 = nblk_k * 12u;                   // 1920
    const uint32_t code_bytes_w4 = nblk_k * 16u;                   // 2560
    const bool fused_q = (a.flags & kVerifyGuInputFp32) != 0u;     // VJ_DS41_K7_FUSE_Q: raw fp32 input
    const bool cp_enabled = (a.coprune_flags & vjcoprune::kFlagEnabled) != 0u;
    const bool am_enabled = (a.coprune_flags & vjcoprune::kFlagAcceptMoe) != 0u;
    const bool sel_enabled = cp_enabled || am_enabled;
    const bool bad = (M == 0u) || (M > MAXM) || (a.dim != kVerifyDim) || (a.inter != kVerifyInter) ||
                     (a.experts == 0u) || !(a.swiglu_limit > 0.0f) ||
                     (a.q3_stride != code_bytes_q3 + (kVerifyDim / 64u) * 4u) ||
                     (a.w4_stride != kVerifyDim / 2u + nblk_k * 2u) ||
                     (a.xq == 0ull) || (!fused_q && (a.xs == 0ull || a.xsum == 0ull)) || (a.idx == 0ull) ||
                     (a.eaq == 0ull) || (a.eas == 0ull) || (a.easum == 0ull) ||
                     (sel_enabled && (a.w == 0ull || a.coprune_kmin == 0u || a.coprune_kmin > kVerifyRouted ||
                                      !(a.coprune_wmin >= 0.0f))) ||
                     (am_enabled && a.commit == 0ull)
#if defined(VJ_VERIFY_MOE_V2) && (VJ_VERIFY_MAXM == 6)
                     || am_enabled
#endif
                     ;
    if (bad || gridDim.x != verify_gu_grid(M) || blockDim.x != kVerifyGuThreads) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    const uint32_t uslot = blockIdx.x / kVerifyOutBlocks;
    const uint32_t oblk = blockIdx.x - uslot * kVerifyOutBlocks;
    const uint32_t np = M * kVerifyRouted;

    __shared__ alignas(16) uint32_t s_pack[MAXM * kVerifyChunkBlocks * kVerifyBlockWords];
    __shared__ float s_val[MAXM * 32u];
    __shared__ uint32_t s_slot[16u * MAXM];
    __shared__ float s_cp_renorm[MAXM];

    GPtr<const int32_t> idxp = gptr<const int32_t>(a.idx);
    int32_t e_lane = (lane64 < np) ? idxp[lane64] : -1;
    // Every lane of every wave participates in the ballot. VEGAJET_DS41_TOPP marks an inactive tail slot with a
    // negative expert id: it is not an error, it contributes zero and is excluded from the expert union.
    const uint64_t bad_ids = __builtin_amdgcn_ballot_w64(
        (lane64 < np) && (e_lane >= 0 && static_cast<uint32_t>(e_lane) >= a.experts));
    if (bad_ids != 0ull) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    // LuckySpec CoPrune (opt-in): run the window-aware core-anchored selector in the s_pack overlay
    // before activation staging; dropped slots fold into the negative-id inactive sentinel and thus
    // vanish from the weight-major expert union and per-token masks.
    if (sel_enabled) {
        vjcoprune::Workspace* ws = reinterpret_cast<vjcoprune::Workspace*>(s_pack);
        GPtr<const float> wcp = gptr<const float>(a.w);
        if (tid < np) {
            const int32_t id = idxp[tid];
            ws->id[tid] = id;
            const float w0 = (id >= 0) ? wcp[tid] : 0.0f;
            ws->w[tid] = (w0 > 0.0f) ? w0 : 0.0f;
            ws->flags[tid] = (id >= 0) ? vjcoprune::kPairActive : 0u;
        }
        if (tid < M) {
            float ss = 0.0f;
            for (uint32_t j = 0u; j < kVerifyRouted; ++j) {
                const uint32_t p = tid * kVerifyRouted + j;
                if (idxp[p] >= 0) {
                    const float w0 = wcp[p];
                    if (w0 > 0.0f) ss += w0;
                }
            }
            ws->tok_sum[tid] = ss;
        }
        __syncthreads();
#if !(defined(VJ_VERIFY_MOE_V2) && (VJ_VERIFY_MAXM == 6))
        if (am_enabled)
            vjcoprune::device_select_acceptmoe_ws(ws, M, kVerifyRouted, a.coprune_kmin,
                                                  a.coprune_wmin, a.commit, s_cp_renorm);
        else
#endif
            vjcoprune::device_select_ws(ws, M, kVerifyRouted, a.coprune_kmin, a.coprune_max_unique,
                                        a.coprune_wmin, s_cp_renorm);
        if (lane64 < np && !(ws->flags[lane64] & vjcoprune::kPairAdmitted)) e_lane = -1;
        __syncthreads();  // all readers done before s_pack is reused for activation staging
    }
    // Wave-ballot expert union: pair j owns its expert iff no lower active pair bit is set in the u64 mask.
    uint32_t n_routed_union = 0u;
    int32_t e_owner = -1;
    for (uint32_t j = 0u; j < np; ++j) {
        const int32_t ej = __builtin_amdgcn_readlane(e_lane, j);
        if (ej < 0) continue;
        const uint64_t mask = __builtin_amdgcn_ballot_w64(e_lane == ej);
        if ((mask & ((1ull << j) - 1ull)) == 0ull) {
            if (n_routed_union == uslot) e_owner = ej;
            ++n_routed_union;
        }
    }
    if (uslot > n_routed_union) return;  // groups past the union (and its trailing shared slot) exit at once
    const bool shared = (uslot == n_routed_union);
    if (!shared && e_owner < 0) {
        if (tid == 0u) mark_status(a.status);
        return;
    }

    const uint32_t wave = tid >> 6;          // 0..15 wave64 (each has two 32-lane half-waves)
    const uint32_t half = tid >> 5;          // 0..31 half-waves, one output row each
    const uint32_t lane32 = tid & 31u;
    // Original-slot bitmask per token (bits 0..5 routed; bit 6 shared).  Token index m is a compile-time
    // constant in every readlane below, so no lane-dependent token index ever reaches readfirstlane.
    // Stored per wave in LDS so it does not consume VGPRs across the chunk loop.
    VJ_VERIFY_TOK6(MAXM, {
        uint32_t sb = 0u;
        if (m < M) {
            if (shared) {
                sb = 1u << 6u;
            } else {
                for (uint32_t s = 0u; s < kVerifyRouted; ++s) {
                    if (__builtin_amdgcn_readlane(e_lane, m * kVerifyRouted + s) == e_owner) sb |= 1u << s;
                }
            }
        }
        if (lane64 == 0u) s_slot[wave * MAXM + m] = sb;
    });
    const uint32_t ridx0 = half << 1;        // two output rows per half-wave (32 rows per block)
    GPtr<const uint8_t> xqp = gptr<const uint8_t>(a.xq);
    GPtr<const float> xsp = gptr<const float>(a.xs);
    GPtr<const int32_t> xsump = gptr<const int32_t>(a.xsum);
    GPtr<int8_t> eaqp = gptr<int8_t>(a.eaq);
    GPtr<float> easp = gptr<float>(a.eas);
    GPtr<int32_t> eiasp = gptr<int32_t>(a.easum);

    for (uint32_t phase = 0u; phase < 2u; ++phase) {
        const uint64_t base = shared
            ? (phase == 0u ? a.sh_gate_img : a.sh_up_img)
            : ((phase == 0u ? a.gate_img : a.up_img) +
               static_cast<uint64_t>(static_cast<uint32_t>(e_owner)) * a.expert_stride);
        const __amdgpu_buffer_rsrc_t rs = make_srd(base);
        float acc[MAXM];
        VJ_VERIFY_TOK6(MAXM, { acc[m] = 0.0f; });

        for (uint32_t chunk = 0u; chunk < kVerifyChunks; ++chunk) {
            if (fused_q) {
                // VJ_DS41_K7_FUSE_Q=1: quantise the raw fp32 fr chunk directly into the padded 48 B/block codec
                // staging, mirroring vj_ds41_k7_gu_fused (32 warps, one 32-element block per warp per step).
                const uint32_t warp = tid >> 5;
                const uint32_t wlane = tid & 31u;
                GPtr<const float> xp = gptr<const float>(a.xq);
                uint8_t* spb = reinterpret_cast<uint8_t*>(s_pack);
                const uint32_t p = shared ? perm_nibble(wlane) : perm_stripe(wlane);
                for (uint32_t bi = warp; bi < M * kVerifyChunkBlocks; bi += 32u) {
                    const uint32_t m = bi >> 5;
                    const uint32_t b_loc = bi & 31u;
                    const uint32_t b = chunk * kVerifyChunkBlocks + b_loc;
                    const float v = xp[static_cast<uint64_t>(m) * kVerifyDim + b * 32u + wlane];
                    const float mx = max32(fabsf(v));
                    const float inv = q8_inv(mx);
                    const int32_t code = q8_round(v, inv);
                    const int32_t isum = sum32_i32(code);
                    const uint32_t pi = (m * kVerifyChunkBlocks + b_loc) * kVerifyBlockWords;
                    spb[pi * 4u + p] = static_cast<uint8_t>(code);
                    if (wlane == 0u) {
                        s_pack[pi + 8u] = __float_as_uint(q8_scale(mx));
                        s_pack[pi + 9u] = static_cast<uint32_t>(isum);
                    }
                }
            } else {
                // Stage this 1024-element chunk for all M tokens in the padded 48 B/block codec layout.
                for (uint32_t i = tid; i < M * (kVerifyChunkBlocks * 8u); i += kVerifyGuThreads) {
                    const uint32_t m = i >> 8;
                    const uint32_t wloc = i & 255u;
                    const uint32_t b_loc = wloc >> 3;
                    const uint32_t j = wloc & 7u;
                    const uint32_t b = chunk * kVerifyChunkBlocks + b_loc;
                    const uint64_t off = static_cast<uint64_t>(m) * kVerifyDim + b * 32u;
                    uint32_t e0, e1, e2, e3;
                    if (shared) {
                        const uint32_t bse = 8u * (j >> 1) + (j & 1u);
                        e0 = bse; e1 = bse + 2u; e2 = bse + 4u; e3 = bse + 6u;
                    } else {
                        const uint32_t bse = (j & 3u) + (j >= 4u ? 16u : 0u);
                        e0 = bse; e1 = bse + 4u; e2 = bse + 8u; e3 = bse + 12u;
                    }
                    const uint32_t p0 = xqp[off + e0], p1 = xqp[off + e1];
                    const uint32_t p2 = xqp[off + e2], p3 = xqp[off + e3];
                    s_pack[(m * kVerifyChunkBlocks + b_loc) * kVerifyBlockWords + j] =
                        p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
                }
                if (tid < M * kVerifyChunkBlocks) {
                    const uint32_t m = tid >> 5;
                    const uint32_t b_loc = tid & 31u;
                    const uint32_t b = chunk * kVerifyChunkBlocks + b_loc;
                    const uint32_t pi = (m * kVerifyChunkBlocks + b_loc) * kVerifyBlockWords;
                    s_pack[pi + 8u] = __float_as_uint(xsp[static_cast<uint64_t>(m) * nblk_k + b]);
                    s_pack[pi + 9u] = static_cast<uint32_t>(xsump[static_cast<uint64_t>(m) * nblk_k + b]);
                }
            }
            __syncthreads();

            if (shared) {
                VJ_GU_ROW_SHARED(acc);
            } else {
                VJ_GU_ROW_ROUTED(acc);
            }
            __syncthreads();
        }

        VJ_VERIFY_TOK6(MAXM, {
            if (m < M) {
                const float r0 = sum32(acc[m]);
                if (lane32 == 0u) {
                    if (phase == 0u) {
                        s_val[m * 32u + half] = r0;
                    } else {
                        s_val[m * 32u + half] = vswiglu(s_val[m * 32u + half], r0, a.swiglu_limit);
                    }
                }
            }
        });
        __syncthreads();
    }

    // Q8 quantise each 32-value output block, one 32-lane half-wave per token.
    VJ_GU_OUT_TOKENS(MAXM, {
        if (m < M && tid >= m * 32u && tid < m * 32u + 32u) {
            const uint32_t t = tid - m * 32u;
            const float v = s_val[m * 32u + t];
            const float mx = max32(fabsf(v));
            const float scale = q8_scale(mx);
            const float inv = q8_inv(mx);
            const int32_t code = q8_round(v, inv);
            const int32_t isum = sum32_i32(code);
            if (shared) {
                const uint32_t pair = m * kVerifySlots + 6u;
                eaqp[static_cast<uint64_t>(pair) * kVerifyInter + oblk * 32u + perm_nibble(t)] = static_cast<int8_t>(code);
                if (t == 0u) {
                    easp[static_cast<uint64_t>(pair) * kVerifyOutBlocks + oblk] = scale;
                    eiasp[static_cast<uint64_t>(pair) * kVerifyOutBlocks + oblk] = isum;
                }
                // VEGAJET_DS41_TOPP: an inactive tail slot (negative id) mirrors vj_ds41_k7_gu and writes a
                // zero activation block for this (token, slot, output block).
                for (uint32_t s = 0u; s < kVerifyRouted; ++s) {
                    if (__builtin_amdgcn_readlane(e_lane, m * kVerifyRouted + s) >= 0) continue;
                    const uint32_t zpair = m * kVerifySlots + s;
                    eaqp[static_cast<uint64_t>(zpair) * kVerifyInter + oblk * 32u + perm_stripe(t)] = 0;
                    if (t == 0u) {
                        easp[static_cast<uint64_t>(zpair) * kVerifyOutBlocks + oblk] = 0.0f;
                        eiasp[static_cast<uint64_t>(zpair) * kVerifyOutBlocks + oblk] = 0;
                    }
                }
            } else {
                const uint32_t sb = s_slot[wave * MAXM + m];
                for (uint32_t s = 0u; s < kVerifyRouted; ++s) {
                    if (((sb >> s) & 1u) == 0u) continue;
                    const uint32_t pair = m * kVerifySlots + s;
                    eaqp[static_cast<uint64_t>(pair) * kVerifyInter + oblk * 32u + perm_stripe(t)] = static_cast<int8_t>(code);
                    if (t == 0u) {
                        easp[static_cast<uint64_t>(pair) * kVerifyOutBlocks + oblk] = scale;
                        eiasp[static_cast<uint64_t>(pair) * kVerifyOutBlocks + oblk] = isum;
                    }
                }
            }
        }
    });
}

#undef VJ_GU_OUT_TOKENS
#undef VJ_GU_ROW_SHARED
#undef VJ_GU_ROW_ROUTED

#if defined(VJ_VERIFY_MOE_V2)
// ------------------------------------------------------------------------------------------------
// VJ_DS41_VERIFY_MOE_V2=1: owner-only activation staging gate/up twin.  Union/CoPrune selection, the
// padded 48 B activation codec layout, per-row dot order, sum32 reduction and Q8 epilogue are identical
// to v1; only tokens owning this union expert (every token for the trailing shared slot) stage and
// quantise an activation chunk, and non-owning tokens skip the routed output max32/q8 epilogue.
// ------------------------------------------------------------------------------------------------
#define VJ_GU_V2_ROW_SHARED(ACC)                                                                 \
    do {                                                                                         \
        const uint32_t roff = (oblk * 32u + half) * a.w4_stride;                                 \
        const uint32_t b = chunk * kVerifyChunkBlocks + lane32;                                  \
        const uint4 wv = ld_b128<3u>(rs, roff + b * 16u);                                        \
        const uint32_t meta = ld_b16<3u>(rs, roff + code_bytes_w4 + b * 2u);                     \
        const float sc = h2f(meta);                                                              \
        VJ_VERIFY_TOK6(MAXM, {                                                                   \
            if (m < M && s_slot[wave * MAXM + m] != 0u) {                                        \
                const uint32_t pi = (m * kVerifyChunkBlocks + lane32) * kVerifyBlockWords;       \
                const uint4* sb4 = reinterpret_cast<const uint4*>(s_pack + pi);                   \
                int32_t dot = dot_q4_bias_lo(wv, sb4[0]);                                         \
                asm volatile("" ::: "memory");                                                   \
                dot = dot_q4_bias_hi(wv, sb4[1], dot);                                            \
                asm volatile("" ::: "memory");                                                   \
                const uint2 xm = *reinterpret_cast<const uint2*>(&s_pack[pi + 8u]);              \
                dot -= 8 * static_cast<int32_t>(xm.y);                                            \
                (ACC)[m] = fmaf(sc * __uint_as_float(xm.x), static_cast<float>(dot), (ACC)[m]);   \
            }                                                                                    \
        });                                                                                      \
    } while (0)

#define VJ_GU_V2_ROW_ROUTED(ACC)                                                                 \
    do {                                                                                         \
        const uint32_t roff = (oblk * 32u + half) * a.q3_stride;                                 \
        const uint32_t b = chunk * kVerifyChunkBlocks + lane32;                                  \
        const u32x3 wv = ld_b96<3u>(rs, roff + b * 12u);                                         \
        const uint32_t meta = ld_b32<3u>(rs, roff + code_bytes_q3 + (b >> 1) * 4u);              \
        const float sc = h2f(meta & 0xFFFFu);                                                    \
        const float zp = h2f(meta >> 16);                                                        \
        VJ_VERIFY_TOK6(MAXM, {                                                                   \
            if (m < M && s_slot[wave * MAXM + m] != 0u) {                                        \
                const uint32_t pi = (m * kVerifyChunkBlocks + lane32) * kVerifyBlockWords;       \
                const uint4* sb4 = reinterpret_cast<const uint4*>(s_pack + pi);                   \
                int32_t dot = dot_q3_lo(wv.x, wv.z, sb4[0]);                                      \
                asm volatile("" ::: "memory");                                                   \
                dot = dot_q3_hi(wv.y, wv.z, sb4[1], dot);                                         \
                asm volatile("" ::: "memory");                                                   \
                const uint2 xm = *reinterpret_cast<const uint2*>(&s_pack[pi + 8u]);              \
                (ACC)[m] = fmaf(sc * __uint_as_float(xm.x),                                       \
                                static_cast<float>(dot) -                                         \
                                    zp * static_cast<float>(static_cast<int32_t>(xm.y)),          \
                                (ACC)[m]);                                                        \
            }                                                                                    \
        });                                                                                      \
    } while (0)

#define VJ_GU_V2_OUT_TOKENS(MAXM, ...)                                                           \
    if constexpr ((MAXM) == 4u) {                                                                \
        const auto quant_out = [&](uint32_t m) __VA_ARGS__;                                      \
        _Pragma("unroll 1")                                                                      \
        for (uint32_t m = 0; m < M; ++m) quant_out(m);                                            \
    } else {                                                                                     \
        VJ_VERIFY_TOK6(MAXM, __VA_ARGS__);                                                        \
    }

template <uint32_t MAXM>
VJ_V_DEV void gu_body_v2(const VerifyGuMArgs& a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane64 = tid & 63u;
    const uint32_t M = a.M;
    const uint32_t nblk_k = kVerifyDim >> 5;
    const uint32_t code_bytes_q3 = nblk_k * 12u;
    const uint32_t code_bytes_w4 = nblk_k * 16u;
    const bool fused_q = (a.flags & kVerifyGuInputFp32) != 0u;
    const bool cp_enabled = (a.coprune_flags & vjcoprune::kFlagEnabled) != 0u;
    const bool am_enabled = (a.coprune_flags & vjcoprune::kFlagAcceptMoe) != 0u;
    const bool sel_enabled = cp_enabled || am_enabled;
    const bool bad = (M == 0u) || (M > MAXM) || (a.dim != kVerifyDim) || (a.inter != kVerifyInter) ||
                     (a.experts == 0u) || !(a.swiglu_limit > 0.0f) ||
                     (a.q3_stride != code_bytes_q3 + (kVerifyDim / 64u) * 4u) ||
                     (a.w4_stride != kVerifyDim / 2u + nblk_k * 2u) ||
                     (a.xq == 0ull) || (!fused_q && (a.xs == 0ull || a.xsum == 0ull)) || (a.idx == 0ull) ||
                     (a.eaq == 0ull) || (a.eas == 0ull) || (a.easum == 0ull) ||
                     (sel_enabled && (a.w == 0ull || a.coprune_kmin == 0u || a.coprune_kmin > kVerifyRouted ||
                                      !(a.coprune_wmin >= 0.0f))) ||
                     (am_enabled && a.commit == 0ull)
#if defined(VJ_VERIFY_MOE_V2) && (VJ_VERIFY_MAXM == 6)
                     || am_enabled
#endif
                     ;
    if (bad || gridDim.x != verify_gu_grid(M) || blockDim.x != kVerifyGuThreads) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    const uint32_t uslot = blockIdx.x / kVerifyOutBlocks;
    const uint32_t oblk = blockIdx.x - uslot * kVerifyOutBlocks;
    const uint32_t np = M * kVerifyRouted;

    __shared__ alignas(16) uint32_t s_pack[MAXM * kVerifyChunkBlocks * kVerifyBlockWords];
    __shared__ float s_val[MAXM * 32u];
    __shared__ uint32_t s_slot[16u * MAXM];
    __shared__ uint32_t s_neg[MAXM];
    __shared__ float s_cp_renorm[MAXM];

    GPtr<const int32_t> idxp = gptr<const int32_t>(a.idx);
    int32_t e_lane = (lane64 < np) ? idxp[lane64] : -1;
    const uint64_t bad_ids = __builtin_amdgcn_ballot_w64(
        (lane64 < np) && (e_lane >= 0 && static_cast<uint32_t>(e_lane) >= a.experts));
    if (bad_ids != 0ull) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    if (sel_enabled) {
        vjcoprune::Workspace* ws = reinterpret_cast<vjcoprune::Workspace*>(s_pack);
        GPtr<const float> wcp = gptr<const float>(a.w);
        if (tid < np) {
            const int32_t id = idxp[tid];
            ws->id[tid] = id;
            const float w0 = (id >= 0) ? wcp[tid] : 0.0f;
            ws->w[tid] = (w0 > 0.0f) ? w0 : 0.0f;
            ws->flags[tid] = (id >= 0) ? vjcoprune::kPairActive : 0u;
        }
        if (tid < M) {
            float ss = 0.0f;
            for (uint32_t j = 0u; j < kVerifyRouted; ++j) {
                const uint32_t p = tid * kVerifyRouted + j;
                if (idxp[p] >= 0) {
                    const float w0 = wcp[p];
                    if (w0 > 0.0f) ss += w0;
                }
            }
            ws->tok_sum[tid] = ss;
        }
        __syncthreads();
        vjcoprune::device_select_ws(ws, M, kVerifyRouted, a.coprune_kmin, a.coprune_max_unique,
                                    a.coprune_wmin, s_cp_renorm);
        if (lane64 < np && !(ws->flags[lane64] & vjcoprune::kPairAdmitted)) e_lane = -1;
        __syncthreads();
    }
    uint32_t n_routed_union = 0u;
    int32_t e_owner = -1;
    for (uint32_t j = 0u; j < np; ++j) {
        const int32_t ej = __builtin_amdgcn_readlane(e_lane, j);
        if (ej < 0) continue;
        const uint64_t mask = __builtin_amdgcn_ballot_w64(e_lane == ej);
        if ((mask & ((1ull << j) - 1ull)) == 0ull) {
            if (n_routed_union == uslot) e_owner = ej;
            ++n_routed_union;
        }
    }
    if (uslot > n_routed_union) return;
    const bool shared = (uslot == n_routed_union);
    if (!shared && e_owner < 0) {
        if (tid == 0u) mark_status(a.status);
        return;
    }

    const uint32_t wave = tid >> 6;
    const uint32_t half = tid >> 5;
    const uint32_t lane32 = tid & 31u;
    VJ_VERIFY_TOK6(MAXM, {
        uint32_t sb = 0u, neg = 0u;
        if (m < M) {
            if (shared) {
                sb = 1u << 6u;
                for (uint32_t s = 0u; s < kVerifyRouted; ++s) {
                    if (__builtin_amdgcn_readlane(e_lane, m * kVerifyRouted + s) < 0) neg |= 1u << s;
                }
            } else {
                for (uint32_t s = 0u; s < kVerifyRouted; ++s) {
                    if (__builtin_amdgcn_readlane(e_lane, m * kVerifyRouted + s) == e_owner) sb |= 1u << s;
                }
            }
        }
        if (lane64 == 0u) {
            s_slot[wave * MAXM + m] = sb;
            if (shared && wave == 0u) s_neg[m] = neg;
        }
    });
    __syncthreads();  // owner masks are read by the activation staging loop below
    GPtr<const uint8_t> xqp = gptr<const uint8_t>(a.xq);
    GPtr<const float> xsp = gptr<const float>(a.xs);
    GPtr<const int32_t> xsump = gptr<const int32_t>(a.xsum);

    for (uint32_t phase = 0u; phase < 2u; ++phase) {
        const uint64_t base = shared
            ? (phase == 0u ? a.sh_gate_img : a.sh_up_img)
            : ((phase == 0u ? a.gate_img : a.up_img) +
               static_cast<uint64_t>(static_cast<uint32_t>(e_owner)) * a.expert_stride);
        const __amdgpu_buffer_rsrc_t rs = make_srd(base);
        float acc[MAXM];
        VJ_VERIFY_TOK6(MAXM, { acc[m] = 0.0f; });

        for (uint32_t chunk = 0u; chunk < kVerifyChunks; ++chunk) {
            uint32_t tid_s = tid;
            asm volatile("" : "+v"(tid_s));  // recompute staging coordinates per chunk (no long-lived regs)
            if (fused_q) {
                const uint32_t warp = tid_s >> 5;
                const uint32_t wlane = tid_s & 31u;
                GPtr<const float> xp = gptr<const float>(a.xq);
                uint8_t* spb = reinterpret_cast<uint8_t*>(s_pack);
                const uint32_t p = shared ? perm_nibble(wlane) : perm_stripe(wlane);
                for (uint32_t bi = warp; bi < M * kVerifyChunkBlocks; bi += 32u) {
                    const uint32_t m = bi >> 5;
                    if (s_slot[m] == 0u) continue;  // non-owning token: skip fp32 load + Q8 requant
                    const uint32_t b_loc = bi & 31u;
                    const uint32_t b = chunk * kVerifyChunkBlocks + b_loc;
                    const float v = xp[static_cast<uint64_t>(m) * kVerifyDim + b * 32u + wlane];
                    const float mx = max32(fabsf(v));
                    const float inv = q8_inv(mx);
                    const int32_t code = q8_round(v, inv);
                    const int32_t isum = sum32_i32(code);
                    const uint32_t pi = (m * kVerifyChunkBlocks + b_loc) * kVerifyBlockWords;
                    spb[pi * 4u + p] = static_cast<uint8_t>(code);
                    if (wlane == 0u) {
                        s_pack[pi + 8u] = __float_as_uint(q8_scale(mx));
                        s_pack[pi + 9u] = static_cast<uint32_t>(isum);
                    }
                }
            } else {
                for (uint32_t i = tid_s; i < M * (kVerifyChunkBlocks * 8u); i += kVerifyGuThreads) {
                    const uint32_t m = i >> 8;
                    if (s_slot[m] == 0u) continue;  // stage only tokens owning this expert
                    const uint32_t wloc = i & 255u;
                    const uint32_t b_loc = wloc >> 3;
                    const uint32_t j = wloc & 7u;
                    const uint32_t b = chunk * kVerifyChunkBlocks + b_loc;
                    const uint64_t off = static_cast<uint64_t>(m) * kVerifyDim + b * 32u;
                    uint32_t e0, e1, e2, e3;
                    if (shared) {
                        const uint32_t bse = 8u * (j >> 1) + (j & 1u);
                        e0 = bse; e1 = bse + 2u; e2 = bse + 4u; e3 = bse + 6u;
                    } else {
                        const uint32_t bse = (j & 3u) + (j >= 4u ? 16u : 0u);
                        e0 = bse; e1 = bse + 4u; e2 = bse + 8u; e3 = bse + 12u;
                    }
                    const uint32_t p0 = xqp[off + e0], p1 = xqp[off + e1];
                    const uint32_t p2 = xqp[off + e2], p3 = xqp[off + e3];
                    s_pack[(m * kVerifyChunkBlocks + b_loc) * kVerifyBlockWords + j] =
                        p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
                }
                if (tid_s < M * kVerifyChunkBlocks) {
                    const uint32_t m = tid_s >> 5;
                    if (s_slot[m] != 0u) {
                        const uint32_t b_loc = tid_s & 31u;
                        const uint32_t b = chunk * kVerifyChunkBlocks + b_loc;
                        const uint32_t pi = (m * kVerifyChunkBlocks + b_loc) * kVerifyBlockWords;
                        s_pack[pi + 8u] = __float_as_uint(xsp[static_cast<uint64_t>(m) * nblk_k + b]);
                        s_pack[pi + 9u] = static_cast<uint32_t>(xsump[static_cast<uint64_t>(m) * nblk_k + b]);
                    }
                }
            }
            __syncthreads();

            if (shared) {
                VJ_GU_V2_ROW_SHARED(acc);
            } else {
                VJ_GU_V2_ROW_ROUTED(acc);
            }
            __syncthreads();
        }

        VJ_VERIFY_TOK6(MAXM, {
            if (m < M && (shared || s_slot[wave * MAXM + m] != 0u)) {
                const float r0 = sum32(acc[m]);
                if (lane32 == 0u) {
                    if (phase == 0u) {
                        s_val[m * 32u + half] = r0;
                    } else {
                        s_val[m * 32u + half] = vswiglu(s_val[m * 32u + half], r0, a.swiglu_limit);
                    }
                }
            }
        });
        __syncthreads();
    }

    GPtr<int8_t> eaqp = gptr<int8_t>(a.eaq);
    GPtr<float> easp = gptr<float>(a.eas);
    GPtr<int32_t> eiasp = gptr<int32_t>(a.easum);
    VJ_GU_V2_OUT_TOKENS(MAXM, {
        if (m < M && (shared || s_slot[m] != 0u) &&
            tid >= m * 32u && tid < m * 32u + 32u) {
            // s_slot/s_neg masks replace readlane(e_lane) in the epilogue.
            const uint32_t t = tid - m * 32u;
            const float v = s_val[m * 32u + t];
            const float mx = max32(fabsf(v));
            const float scale = q8_scale(mx);
            const float inv = q8_inv(mx);
            const int32_t code = q8_round(v, inv);
            const int32_t isum = sum32_i32(code);
            if (shared) {
                const uint32_t pair = m * kVerifySlots + 6u;
                eaqp[static_cast<uint64_t>(pair) * kVerifyInter + oblk * 32u + perm_nibble(t)] = static_cast<int8_t>(code);
                if (t == 0u) {
                    easp[static_cast<uint64_t>(pair) * kVerifyOutBlocks + oblk] = scale;
                    eiasp[static_cast<uint64_t>(pair) * kVerifyOutBlocks + oblk] = isum;
                }
                const uint32_t neg = s_neg[m];
                for (uint32_t s = 0u; s < kVerifyRouted; ++s) {
                    if (((neg >> s) & 1u) == 0u) continue;
                    const uint32_t zpair = m * kVerifySlots + s;
                    eaqp[static_cast<uint64_t>(zpair) * kVerifyInter + oblk * 32u + perm_stripe(t)] = 0;
                    if (t == 0u) {
                        easp[static_cast<uint64_t>(zpair) * kVerifyOutBlocks + oblk] = 0.0f;
                        eiasp[static_cast<uint64_t>(zpair) * kVerifyOutBlocks + oblk] = 0;
                    }
                }
            } else {
                const uint32_t sb = s_slot[m];
                for (uint32_t s = 0u; s < kVerifyRouted; ++s) {
                    if (((sb >> s) & 1u) == 0u) continue;
                    const uint32_t pair = m * kVerifySlots + s;
                    eaqp[static_cast<uint64_t>(pair) * kVerifyInter + oblk * 32u + perm_stripe(t)] = static_cast<int8_t>(code);
                    if (t == 0u) {
                        easp[static_cast<uint64_t>(pair) * kVerifyOutBlocks + oblk] = scale;
                        eiasp[static_cast<uint64_t>(pair) * kVerifyOutBlocks + oblk] = isum;
                    }
                }
            }
        }
    });
}

#undef VJ_GU_V2_OUT_TOKENS
#undef VJ_GU_V2_ROW_SHARED
#undef VJ_GU_V2_ROW_ROUTED
#endif  // VJ_VERIFY_MOE_V2

// ------------------------------------------------------------------------------------------------
// Down + combine + direct_push_3 body
// ------------------------------------------------------------------------------------------------
template <uint32_t MAXM>
VJ_V_DEV void down_body(const VerifyDownMArgs& a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane64 = tid & 63u;
    const uint32_t wave = tid >> 6;
    const uint32_t roww = lane64 >> 3;
    const uint32_t klane = lane64 & 7u;
    const uint32_t M = a.M;
    const uint32_t nblk = kVerifyDownBlocks;
    const uint32_t q3_code_bytes = nblk * 12u;
    const uint32_t w4_code_bytes = nblk * 16u;
    const ArTileDesc& ar = a.ar;
    const bool cp_enabled = (a.coprune_flags & vjcoprune::kFlagEnabled) != 0u;
    const bool am_enabled = (a.coprune_flags & vjcoprune::kFlagAcceptMoe) != 0u;
    const bool sel_enabled = cp_enabled || am_enabled;
    bool bad = (M == 0u) || (M > MAXM) || (a.dim != kVerifyDim) || (a.inter != kVerifyInter) ||
               (a.experts == 0u) ||
               (a.q3_stride != q3_code_bytes + (kVerifyInter / 64u) * 4u) ||
               (a.w4_stride != kVerifyInter / 2u + nblk * 2u) ||
               (a.eaq == 0ull) || (a.eas == 0ull) || (a.easum == 0ull) || (a.idx == 0ull) || (a.w == 0ull) ||
               (ar.rows != static_cast<uint64_t>(M) * kVerifyDim) || (ar.tile_rows < 512u) ||
               ((ar.tile_rows & 7u) != 0u) ||
               (ar.reserved[1] != 0u && ar.reserved[1] != ar.rows) ||
               (sel_enabled && (a.coprune_kmin == 0u || a.coprune_kmin > kVerifyRouted ||
                                !(a.coprune_wmin >= 0.0f))) ||
               am_enabled;
    if (!bad) bad = !vegajet::bar0::direct_push_3(ar, 0u, kVerifyDim, kVerifyDim);
    if (bad || gridDim.x != verify_down_grid()) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    const uint32_t tile = blockIdx.x;
    const uint32_t r0 = tile * kVerifyTileRows;
    if (r0 >= kVerifyDim) return;  // uniform
    const uint32_t r_end = (r0 + kVerifyTileRows < kVerifyDim) ? (r0 + kVerifyTileRows) : kVerifyDim;
    // Uniform even on the last tile. Keep it scalar across the M4 expert
    // loop instead of retaining a VGPR for the saturated subtraction.
    const uint32_t valid_rows = MAXM == 4u ? __builtin_amdgcn_readfirstlane(r_end - r0) : r_end - r0;

    __shared__ alignas(16) float s_ed[MAXM * kVerifySlots * kVerifyTileRows];
    __shared__ float s_post[MAXM * 4u];
    __shared__ float s_comb[MAXM * 16u];
    __shared__ float s_cp_renorm[MAXM];

    const uint32_t np = M * kVerifyRouted;
    GPtr<const int32_t> idxp = gptr<const int32_t>(a.idx);
    GPtr<const float> wp = gptr<const float>(a.w);
    // VEGAJET_DS41_TOPP: a slot with negative expert id or zero weight is inactive (mirrors k7_slot_active).
    // Fold it into the e_lane sentinel -1 so the expert union, token masks and status gate all skip it.
    // When CoPrune is armed the weight-zero skip is replaced by the selector admission mask below.
    int32_t e_lane = -1;
    if (lane64 < np) {
        const int32_t raw = idxp[lane64];
        if (raw >= 0 && (sel_enabled || wp[lane64] != 0.0f)) e_lane = raw;
    }
    const uint64_t bad_ids = __builtin_amdgcn_ballot_w64(
        (lane64 < np) && (e_lane >= 0 && static_cast<uint32_t>(e_lane) >= a.experts));
    if (bad_ids != 0ull) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    // LuckySpec CoPrune (opt-in): same window selection as the gu kernel, overlaid on s_ed before the
    // zero-init.  Dropped slots become e_lane=-1 and leave the expert union; Eq. 6 renorm is applied to
    // the per-slot routing weights when the tile contribution is written.
    if (sel_enabled) {
        vjcoprune::Workspace* ws = reinterpret_cast<vjcoprune::Workspace*>(s_ed);
        if (tid < np) {
            const int32_t id = idxp[tid];
            ws->id[tid] = id;
            const float w0 = (id >= 0) ? wp[tid] : 0.0f;
            ws->w[tid] = (w0 > 0.0f) ? w0 : 0.0f;
            ws->flags[tid] = (id >= 0) ? vjcoprune::kPairActive : 0u;
        }
        if (tid < M) {
            float ss = 0.0f;
            for (uint32_t j = 0u; j < kVerifyRouted; ++j) {
                const uint32_t p = tid * kVerifyRouted + j;
                if (idxp[p] >= 0) {
                    const float w0 = wp[p];
                    if (w0 > 0.0f) ss += w0;
                }
            }
            ws->tok_sum[tid] = ss;
        }
        __syncthreads();
        vjcoprune::device_select_ws(ws, M, kVerifyRouted, a.coprune_kmin, a.coprune_max_unique,
                                    a.coprune_wmin, s_cp_renorm);
        if (lane64 < np && !(ws->flags[lane64] & vjcoprune::kPairAdmitted)) e_lane = -1;
        __syncthreads();  // all readers done before s_ed is zero-initialized
    }
    // Build the short M4 schedule once per tile, in the same first-active
    // order as the wave-ballot union. It remains live while s_ed is filled.
    __shared__ VerifyM4ExpertSlots m4_schedule[MAXM == 4u ? kVerifyM4Pairs : 1u];
    __shared__ int32_t m4_pairs[MAXM == 4u ? kVerifyM4Pairs : 1u];
    __shared__ uint32_t m4_count;
    uint32_t n_routed_union = 0u;
    if constexpr (MAXM == 4u) {
        if (tid < np) m4_pairs[tid] = e_lane;
        __syncthreads();
        if (tid == 0u) m4_count = verify_m4_expert_schedule(m4_pairs, np, m4_schedule);
        __syncthreads();
        n_routed_union = m4_count;
    } else {
        for (uint32_t j = 0u; j < np; ++j) {
            const int32_t ej = __builtin_amdgcn_readlane(e_lane, j);
            if (ej < 0) continue;
            const uint64_t mask = __builtin_amdgcn_ballot_w64(e_lane == ej);
            if ((mask & ((1ull << j) - 1ull)) == 0ull) ++n_routed_union;
        }
    }
    const uint32_t n_union = n_routed_union + 1u;  // trailing shared slot
    const uint32_t nblk8 = kVerifyTileRows >> 3;   // 11 blocks of 8 rows per tile
    const uint32_t total_units = n_union * nblk8;

    GPtr<const uint4> eaq4 = gptr<const uint4>(a.eaq);
    GPtr<const float> easp = gptr<const float>(a.eas);
    GPtr<const int32_t> easump = gptr<const int32_t>(a.easum);

    // Zero every token/slot row first: VEGAJET_DS41_TOPP inactive slots and union experts no token of this tile
    // owns never write s_ed above, and combine7 must see an exact 0 contribution for them.
    for (uint32_t i = tid; i < M * kVerifySlots * kVerifyTileRows; i += blockDim.x) s_ed[i] = 0.0f;
    __syncthreads();

#pragma unroll 1
    for (uint32_t unit = MAXM == 4u ? 0u : wave;
         MAXM == 4u ? wave < nblk8 && unit < n_union : unit < total_units;
         unit += MAXM == 4u ? 1u : 16u) {
        // M4 pins each wave to one 8-row strip. Only the expert slot changes
        // in the loop, avoiding the divergent unit/11 address arithmetic.
        const uint32_t uslot = MAXM == 4u ? unit : unit / nblk8;
        const uint32_t blk8 = MAXM == 4u ? wave : unit - uslot * nblk8;
        const uint32_t local_row = (blk8 << 3) + roww;
        if (MAXM != 4u && local_row >= valid_rows) continue;
        const uint32_t gr = r0 + ((MAXM == 4u && local_row >= valid_rows) ? 0u : local_row);
        const bool shared = (uslot == n_routed_union);

        int32_t e_owner = -1;
        uint32_t as_bits = 0x3FFFFu;  // 3 bits/token, all 7 (inactive)
        uint64_t sb_bits = 0ull;
        if constexpr (MAXM == 4u) {
            if (!shared) {
                e_owner = m4_schedule[uslot].id;
                as_bits = m4_schedule[uslot].first;
                sb_bits = m4_schedule[uslot].mask;
            }
        } else if (!shared) {
            uint32_t cur = 0u;
#pragma unroll 1
            for (uint32_t j = 0u; j < np; ++j) {
                const int32_t ej = __builtin_amdgcn_readlane(e_lane, j);
                if (ej < 0) continue;
                const uint64_t mask = __builtin_amdgcn_ballot_w64(e_lane == ej);
                if ((mask & ((1ull << j) - 1ull)) == 0ull) {
                    if (cur == uslot) { e_owner = ej; break; }
                    ++cur;
                }
            }
        }
        if (!shared && e_owner < 0) {
            if (tid == 0u) mark_status(a.status);
            return;
        }

        // Per-token owning slot (3 bits each, 7 = inactive) and full slot mask (6 bits each) for this
        // union expert.  Computed once per (union slot, row block) so the token loop never re-walks the
        // ballot table.
        if (MAXM != 4u && !shared) {
            VJ_VERIFY_TOK6(MAXM, {
                uint32_t sb = 0u, as = 7u;
                if (m < M) {
                    for (uint32_t s = 0u; s < kVerifyRouted; ++s) {
                        if (__builtin_amdgcn_readlane(e_lane, m * kVerifyRouted + s) == e_owner) {
                            sb |= 1u << s;
                            if (as == 7u) as = s;
                        }
                    }
                }
                sb_bits |= static_cast<uint64_t>(sb) << (6u * m);
                as_bits = (as_bits & ~(7u << (3u * m))) | (as << (3u * m));
            });
        }

        // M4: keep one token's accumulator and activation address live. The
        // K stripe and reduction order are identical; M4 can reread weights
        // to keep the kernel spill-free at 40 VGPR.
        if constexpr (MAXM == 4u) {
            const uint64_t base = shared ? a.sh_down_img : a.down_img + uint64_t(e_owner) * a.expert_stride;
            const auto rs = make_srd(base);
            const uint32_t roff = gr * (shared ? a.w4_stride : a.q3_stride);
#pragma unroll 1
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t as = shared ? 6u : ((as_bits >> (3u * m)) & 7u);
                if (as == 7u) continue;
                float acc = 0.0f;
#pragma unroll 1
                for (uint32_t kc = 0; kc < 3u; ++kc) {
                    const uint32_t b = klane + (kc << 3);
                    const uint32_t ai = (m * kVerifySlots + as) * nblk + b;
                    const uint4* xu = eaq4 + (ai << 1);
                    if (shared) {
                        const uint4 wv = ld_b128<3u>(rs, roff + b * 16u);
                        const float sc = h2f(ld_b16<3u>(rs, roff + w4_code_bytes + b * 2u));
                        int32_t dot = dot_q4_bias_lo(wv, xu[0]);
                        asm volatile("" ::: "memory");
                        dot = dot_q4_bias_hi(wv, xu[1], dot);
                        dot -= 8 * easump[ai];
                        acc = fmaf(sc * easp[ai], static_cast<float>(dot), acc);
                    } else {
                        const u32x3 wv = ld_b96<3u>(rs, roff + b * 12u);
                        const uint32_t meta = ld_b32<3u>(rs, roff + q3_code_bytes + (b >> 1) * 4u);
                        const float sc = h2f(meta & 0xFFFFu), zp = h2f(meta >> 16);
                        int32_t dot = dot_q3_lo(wv.x, wv.z, xu[0]);
                        asm volatile("" ::: "memory");
                        dot = dot_q3_hi(wv.y, wv.z, xu[1], dot);
                        acc = fmaf(sc * easp[ai], static_cast<float>(dot) - zp * static_cast<float>(easump[ai]), acc);
                    }
                }
                const float r8 = sum8(acc);
                const uint32_t dst = m * kVerifySlots * kVerifyTileRows + local_row;
                if (shared) {
                    if (klane == 0u && local_row < valid_rows) s_ed[dst + 6u * kVerifyTileRows] = r8;
                } else {
                    const uint32_t sb = (static_cast<uint32_t>(sb_bits) >> (6u * m)) & 0x3Fu;
                    for (uint32_t s = 0; s < kVerifyRouted; ++s) {
                        if (((sb >> s) & 1u) == 0u) continue;
                        float rw = uniform_f32(wp[m * kVerifyRouted + s]);
                        if (cp_enabled) rw *= s_cp_renorm[m];
                        if (klane == 0u && local_row < valid_rows) s_ed[dst + s * kVerifyTileRows] = r8 * rw;
                    }
                }
            }
            continue;
        }

        // v7 k7_down row striping: 8 rows x 8 k-lanes per wave, block order b = klane, klane+8, +16.
        // The weight block for each stripe is loaded once and dotted against every owning token before
        // advancing, keeping only one weight block live (<=48 VGPR) while still streaming weights once.
        float acc[MAXM];
        VJ_VERIFY_TOK6(MAXM, { acc[m] = 0.0f; });

        if (shared) {
            const __amdgpu_buffer_rsrc_t rs = make_srd(a.sh_down_img);
            const uint32_t roff = gr * a.w4_stride;
#pragma unroll 1
            for (uint32_t kc = 0u; kc < 3u; ++kc) {
                const uint32_t b = klane + (kc << 3);
                const uint4 wv = ld_b128<3u>(rs, roff + b * 16u);
                const uint32_t meta = ld_b16<3u>(rs, roff + w4_code_bytes + b * 2u);
                const float sc = h2f(meta);
                VJ_VERIFY_TOK6(MAXM, {
                    if (m < M) {
                        const uint32_t ai = (m * kVerifySlots + 6u) * nblk + b;
                        const uint4* xu = eaq4 + (ai << 1);
                        int32_t dot = dot_q4_bias_lo(wv, xu[0]);
                        asm volatile("" ::: "memory");
                        dot = dot_q4_bias_hi(wv, xu[1], dot);
                        asm volatile("" ::: "memory");
                        dot -= 8 * easump[ai];
                        acc[m] = fmaf(sc * easp[ai], static_cast<float>(dot), acc[m]);
                    }
                });
            }
            VJ_VERIFY_TOK6(MAXM, {
                if (m < M) {
                    const float r8 = sum8(acc[m]);
                    if (klane == 0u)
                        s_ed[m * kVerifySlots * kVerifyTileRows + 6u * kVerifyTileRows + local_row] = r8;
                }
            });
        } else {
            const uint64_t base = a.down_img + static_cast<uint64_t>(static_cast<uint32_t>(e_owner)) * a.expert_stride;
            const __amdgpu_buffer_rsrc_t rs = make_srd(base);
            const uint32_t roff = gr * a.q3_stride;
#pragma unroll 1
            for (uint32_t kc = 0u; kc < 3u; ++kc) {
                asm volatile("" : "+v"(as_bits));  // keep per-token activation addresses inside the K loop (<=48 VGPR)
                const uint32_t b = klane + (kc << 3);
                const u32x3 wv = ld_b96<3u>(rs, roff + b * 12u);
                const uint32_t meta = ld_b32<3u>(rs, roff + q3_code_bytes + (b >> 1) * 4u);
                const float sc = h2f(meta & 0xFFFFu);
                const float zp = h2f(meta >> 16);
                VJ_VERIFY_TOK6(MAXM, {
                    const uint32_t as = (as_bits >> (3u * m)) & 7u;
                    if (m < M && as < kVerifyRouted) {
                        const uint32_t ai = (m * kVerifySlots + as) * nblk + b;
                        const uint4* xu = eaq4 + (ai << 1);
                        int32_t dot = dot_q3_lo(wv.x, wv.z, xu[0]);
                        asm volatile("" ::: "memory");
                        dot = dot_q3_hi(wv.y, wv.z, xu[1], dot);
                        asm volatile("" ::: "memory");
                        acc[m] = fmaf(sc * easp[ai],
                                      static_cast<float>(dot) - zp * static_cast<float>(easump[ai]), acc[m]);
                    }
                });
            }
            VJ_VERIFY_TOK6(MAXM, {
                const uint32_t sb = static_cast<uint32_t>((sb_bits >> (6u * m)) & 0x3Fu);
                if (m < M && sb != 0u) {
                    const float r8 = sum8(acc[m]);
                    for (uint32_t s = 0u; s < kVerifyRouted; ++s) {
                        if (((sb >> s) & 1u) == 0u) continue;
                        float rw = uniform_f32(wp[m * kVerifyRouted + s]);
                        if (cp_enabled) rw *= s_cp_renorm[m];
                        if (klane == 0u)
                            s_ed[m * kVerifySlots * kVerifyTileRows + s * kVerifyTileRows + local_row] = r8 * rw;
                    }
                }
            });
        }
    }
    const bool hc_post = (a.hc != 0ull);
    if (hc_post && (a.post == 0ull || a.comb == 0ull)) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    if (hc_post) {
        for (uint32_t i = tid; i < M * 4u; i += blockDim.x) {
            const uint32_t m = i >> 2, k = i & 3u;
            s_post[i] = ld_nt_f32(gptr<const float>(a.post + static_cast<uint64_t>(m) * 16u) + k);
        }
        for (uint32_t i = tid; i < M * 16u; i += blockDim.x) {
            const uint32_t m = i >> 4, j = i & 15u;
            s_comb[i] = ld_nt_f32(gptr<const float>(a.comb + static_cast<uint64_t>(m) * 64u) + j);
        }
    }
    __syncthreads();

    bool ar_bad = (ar.out == 0ull) || (ar.rx == 0ull) || (ar.flag == 0ull);
    for (uint32_t c = 0u; c < 3u; ++c)
        ar_bad = ar_bad || ar.peer_rx[c] == 0ull || ar.peer_flag[c] == 0ull;
    if (ar_bad) {
        if (tid == 0u) mark_status(a.status);
        return;
    }

    const uint32_t npairs = valid_rows >> 1;
    for (uint32_t m = 0u; m < M; ++m) {
        if (tid < npairs) {
            const uint32_t rl = tid << 1;
            const uint32_t eb = m * kVerifySlots * kVerifyTileRows;
            const float v0 = combine7(s_ed[eb + 0u * kVerifyTileRows + rl], s_ed[eb + 1u * kVerifyTileRows + rl],
                                      s_ed[eb + 2u * kVerifyTileRows + rl], s_ed[eb + 3u * kVerifyTileRows + rl],
                                      s_ed[eb + 4u * kVerifyTileRows + rl], s_ed[eb + 5u * kVerifyTileRows + rl],
                                      s_ed[eb + 6u * kVerifyTileRows + rl]);
            const float v1 = combine7(s_ed[eb + 0u * kVerifyTileRows + rl + 1u], s_ed[eb + 1u * kVerifyTileRows + rl + 1u],
                                      s_ed[eb + 2u * kVerifyTileRows + rl + 1u], s_ed[eb + 3u * kVerifyTileRows + rl + 1u],
                                      s_ed[eb + 4u * kVerifyTileRows + rl + 1u], s_ed[eb + 5u * kVerifyTileRows + rl + 1u],
                                      s_ed[eb + 6u * kVerifyTileRows + rl + 1u]);
            vegajet::bar0::push_pair_3(ar, m * kVerifyDim + r0 + rl, v0, v1);
        }
    }
    if (!vegajet::bar0::publish_and_wait<true>(ar, tile, tid, reinterpret_cast<uint32_t*>(a.status))) return;

    const uint32_t pairs_row = ar_row_stride(ar) >> 1;
    const uint64_t bank_p = static_cast<uint64_t>(ar.epoch & 1u) * ar.n * pairs_row;
    const GPtr<const uint32_t> rx = gptr<const uint32_t>(ar.rx) + bank_p;
    GPtr<float> outp = gptr<float>(ar.out);
    const uint32_t p0 = r0 >> 1;
    for (uint32_t m = 0u; m < M; ++m) {
        if (tid < npairs) {
            const uint64_t off = static_cast<uint64_t>(m) * (kVerifyDim >> 1) + p0 + tid;
            const uint32_t w0 = nt_load_u32(rx + off);
            const uint32_t w1 = nt_load_u32(rx + pairs_row + off);
            const uint32_t w2 = nt_load_u32(rx + 2ull * pairs_row + off);
            const uint32_t r = r0 + (tid << 1);
            const uint64_t oi = static_cast<uint64_t>(m) * kVerifyDim + r;
            const float f0 = wire_reduce3(w0, w1, w2, 0u);
            const float f1 = wire_reduce3(w0, w1, w2, 1u);
            outp[oi] = f0;
            outp[oi + 1u] = f1;
            if (!hc_post) continue;
            GPtr<float> hcp = gptr<float>(a.hc + static_cast<uint64_t>(m) * (16ull * kVerifyDim));
#pragma unroll 1
            for (uint32_t e = 0u; e < 2u; ++e) {
                const uint32_t rr = r + e;
                const float fv = (e == 0u) ? f0 : f1;
                float res[4];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j)
                    res[j] = ld_nt_f32(hcp + static_cast<uint64_t>(j) * kVerifyDim + rr);
#pragma unroll 1
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const float pk = s_post[m * 4u + k];
                    const float c0 = s_comb[m * 16u + k], c1 = s_comb[m * 16u + 4u + k];
                    const float c2 = s_comb[m * 16u + 8u + k], c3 = s_comb[m * 16u + 12u + k];
                    hcp[static_cast<uint64_t>(k) * kVerifyDim + rr] =
                        hc_post_elem(fv, res[0], res[1], res[2], res[3], pk, c0, c1, c2, c3);
                }
            }
        }
    }
}

#if defined(VJ_VERIFY_MOE_V2)
// ------------------------------------------------------------------------------------------------
// VJ_DS41_VERIFY_MOE_V2=1: weight-once K-outer M<=4 down twin.  Each union expert's Q3 tile (and the
// shared W4 tile) is loaded once per K block and dotted against every owning token's staged activation,
// accumulating all M tokens before the sum8/slot epilogue.  Slot order, inactive zeros, combine7, hc_post
// and the BAR0 FP16-wire AllReduce epilogue are identical to v1.
// ------------------------------------------------------------------------------------------------
VJ_V_DEV void down_body_v2_m4(const VerifyDownMArgs& a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane64 = tid & 63u;
    const uint32_t wave = tid >> 6;
    const uint32_t roww = lane64 >> 3;
    const uint32_t klane = lane64 & 7u;
    const uint32_t M = a.M;
    const uint32_t nblk = kVerifyDownBlocks;
    const uint32_t q3_code_bytes = nblk * 12u;
    const uint32_t w4_code_bytes = nblk * 16u;
    const ArTileDesc& ar = a.ar;
    const bool cp_enabled = (a.coprune_flags & vjcoprune::kFlagEnabled) != 0u;
    const bool am_enabled = (a.coprune_flags & vjcoprune::kFlagAcceptMoe) != 0u;
    const bool sel_enabled = cp_enabled || am_enabled;
    bool bad = (M == 0u) || (M > 4u) || (a.dim != kVerifyDim) || (a.inter != kVerifyInter) ||
               (a.experts == 0u) ||
               (a.q3_stride != q3_code_bytes + (kVerifyInter / 64u) * 4u) ||
               (a.w4_stride != kVerifyInter / 2u + nblk * 2u) ||
               (a.eaq == 0ull) || (a.eas == 0ull) || (a.easum == 0ull) || (a.idx == 0ull) || (a.w == 0ull) ||
               (ar.rows != static_cast<uint64_t>(M) * kVerifyDim) || (ar.tile_rows < 512u) ||
               ((ar.tile_rows & 7u) != 0u) ||
               (ar.reserved[1] != 0u && ar.reserved[1] != ar.rows) ||
               (sel_enabled && (a.coprune_kmin == 0u || a.coprune_kmin > kVerifyRouted ||
                                !(a.coprune_wmin >= 0.0f))) ||
               am_enabled;
    if (!bad) bad = !vegajet::bar0::direct_push_3(ar, 0u, kVerifyDim, kVerifyDim);
    if (bad || gridDim.x != verify_down_grid()) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    const uint32_t tile = blockIdx.x;
    const uint32_t r0 = tile * kVerifyTileRows;
    if (r0 >= kVerifyDim) return;
    const uint32_t r_end = (r0 + kVerifyTileRows < kVerifyDim) ? (r0 + kVerifyTileRows) : kVerifyDim;
    const uint32_t valid_rows = __builtin_amdgcn_readfirstlane(r_end - r0);

    __shared__ alignas(16) float s_ed[4u * kVerifySlots * kVerifyTileRows];
    __shared__ float s_post[4u * 4u];
    __shared__ float s_comb[4u * 16u];
    __shared__ float s_cp_renorm[4u];

    const uint32_t np = M * kVerifyRouted;
    GPtr<const int32_t> idxp = gptr<const int32_t>(a.idx);
    GPtr<const float> wp = gptr<const float>(a.w);
    int32_t e_lane = -1;
    if (lane64 < np) {
        const int32_t raw = idxp[lane64];
        if (raw >= 0 && (sel_enabled || wp[lane64] != 0.0f)) e_lane = raw;
    }
    const uint64_t bad_ids = __builtin_amdgcn_ballot_w64(
        (lane64 < np) && (e_lane >= 0 && static_cast<uint32_t>(e_lane) >= a.experts));
    if (bad_ids != 0ull) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    if (sel_enabled) {
        vjcoprune::Workspace* ws = reinterpret_cast<vjcoprune::Workspace*>(s_ed);
        if (tid < np) {
            const int32_t id = idxp[tid];
            ws->id[tid] = id;
            const float w0 = (id >= 0) ? wp[tid] : 0.0f;
            ws->w[tid] = (w0 > 0.0f) ? w0 : 0.0f;
            ws->flags[tid] = (id >= 0) ? vjcoprune::kPairActive : 0u;
        }
        if (tid < M) {
            float ss = 0.0f;
            for (uint32_t j = 0u; j < kVerifyRouted; ++j) {
                const uint32_t p = tid * kVerifyRouted + j;
                if (idxp[p] >= 0) {
                    const float w0 = wp[p];
                    if (w0 > 0.0f) ss += w0;
                }
            }
            ws->tok_sum[tid] = ss;
        }
        __syncthreads();
        vjcoprune::device_select_ws(ws, M, kVerifyRouted, a.coprune_kmin, a.coprune_max_unique,
                                    a.coprune_wmin, s_cp_renorm);
        if (lane64 < np && !(ws->flags[lane64] & vjcoprune::kPairAdmitted)) e_lane = -1;
        __syncthreads();
    }
    __shared__ VerifyM4ExpertSlots m4_schedule[kVerifyM4Pairs];
    __shared__ int32_t m4_pairs[kVerifyM4Pairs];
    __shared__ uint32_t m4_count;
    if (tid < np) m4_pairs[tid] = e_lane;
    __syncthreads();
    if (tid == 0u) m4_count = verify_m4_expert_schedule(m4_pairs, np, m4_schedule);
    __syncthreads();
    const uint32_t n_routed_union = m4_count;
    const uint32_t n_union = n_routed_union + 1u;
    const uint32_t nblk8 = kVerifyTileRows >> 3;

    GPtr<const uint4> eaq4 = gptr<const uint4>(a.eaq);
    GPtr<const float> easp = gptr<const float>(a.eas);
    GPtr<const int32_t> easump = gptr<const int32_t>(a.easum);

    for (uint32_t i = tid; i < M * kVerifySlots * kVerifyTileRows; i += blockDim.x) s_ed[i] = 0.0f;
    __syncthreads();

#pragma unroll 1
    for (uint32_t uslot = 0u; wave < nblk8 && uslot < n_union; ++uslot) {
        const uint32_t blk8 = wave;
        const uint32_t local_row = (blk8 << 3) + roww;
        const uint32_t gr = r0 + ((local_row >= valid_rows) ? 0u : local_row);
        const bool shared = (uslot == n_routed_union);
        int32_t e_owner = -1;
        if (!shared) e_owner = m4_schedule[uslot].id;
        if (!shared && e_owner < 0) {
            if (tid == 0u) mark_status(a.status);
            return;
        }
        const uint64_t base = shared ? a.sh_down_img : a.down_img + uint64_t(static_cast<uint32_t>(e_owner)) * a.expert_stride;
        const __amdgpu_buffer_rsrc_t rs = make_srd(base);
        const uint32_t roff = gr * (shared ? a.w4_stride : a.q3_stride);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (shared) {
#pragma unroll 1
            for (uint32_t kc = 0u; kc < 3u; ++kc) {
                const uint32_t b = klane + (kc << 3);
                const uint4 wv = ld_b128<3u>(rs, roff + b * 16u);
                const float sc = h2f(ld_b16<3u>(rs, roff + w4_code_bytes + b * 2u));
#pragma unroll 1
                for (uint32_t m = 0u; m < M; ++m) {
                    const uint32_t ai = (m * kVerifySlots + 6u) * nblk + b;
                    const uint4* xu = eaq4 + (ai << 1);
                    int32_t dot = dot_q4_bias_lo(wv, xu[0]);
                    asm volatile("" ::: "memory");
                    dot = dot_q4_bias_hi(wv, xu[1], dot);
                    asm volatile("" ::: "memory");
                    dot -= 8 * easump[ai];
                    float old = acc0;
                    if (m == 1u) old = acc1; else if (m == 2u) old = acc2; else if (m == 3u) old = acc3;
                    const float nv = fmaf(sc * easp[ai], static_cast<float>(dot), old);
                    if (m == 0u) acc0 = nv; else if (m == 1u) acc1 = nv; else if (m == 2u) acc2 = nv; else acc3 = nv;
                }
            }
#pragma unroll 1
            for (uint32_t m = 0u; m < M; ++m) {
                float old = acc0;
                if (m == 1u) old = acc1; else if (m == 2u) old = acc2; else if (m == 3u) old = acc3;
                const float r8 = sum8(old);
                if (klane == 0u && local_row < valid_rows)
                    s_ed[m * kVerifySlots * kVerifyTileRows + 6u * kVerifyTileRows + local_row] = r8;
            }
        } else {
            const uint32_t as_bits = m4_schedule[uslot].first;
#pragma unroll 1
            for (uint32_t kc = 0u; kc < 3u; ++kc) {
                const uint32_t b = klane + (kc << 3);
                const u32x3 wv = ld_b96<3u>(rs, roff + b * 12u);
                const uint32_t meta = ld_b32<3u>(rs, roff + q3_code_bytes + (b >> 1) * 4u);
                const float sc = h2f(meta & 0xFFFFu), zp = h2f(meta >> 16);
#pragma unroll 1
                for (uint32_t m = 0u; m < M; ++m) {
                    const uint32_t as = (as_bits >> (3u * m)) & 7u;
                    if (as >= kVerifyRouted) continue;
                    const uint32_t ai = (m * kVerifySlots + as) * nblk + b;
                    const uint4* xu = eaq4 + (ai << 1);
                    int32_t dot = dot_q3_lo(wv.x, wv.z, xu[0]);
                    asm volatile("" ::: "memory");
                    dot = dot_q3_hi(wv.y, wv.z, xu[1], dot);
                    asm volatile("" ::: "memory");
                    float old = acc0;
                    if (m == 1u) old = acc1; else if (m == 2u) old = acc2; else if (m == 3u) old = acc3;
                    const float nv = fmaf(sc * easp[ai], static_cast<float>(dot) - zp * static_cast<float>(easump[ai]), old);
                    if (m == 0u) acc0 = nv; else if (m == 1u) acc1 = nv; else if (m == 2u) acc2 = nv; else acc3 = nv;
                }
            }
            const uint32_t sb_bits = m4_schedule[uslot].mask;
#pragma unroll 1
            for (uint32_t m = 0u; m < M; ++m) {
                const uint32_t sb = (sb_bits >> (6u * m)) & 0x3Fu;
                if (sb == 0u) continue;
                float old = acc0;
                if (m == 1u) old = acc1; else if (m == 2u) old = acc2; else if (m == 3u) old = acc3;
                const float r8 = sum8(old);
                for (uint32_t s = 0u; s < kVerifyRouted; ++s) {
                    if (((sb >> s) & 1u) == 0u) continue;
                    float rw = uniform_f32(wp[m * kVerifyRouted + s]);
                    if (cp_enabled) rw *= s_cp_renorm[m];
                    if (klane == 0u && local_row < valid_rows)
                        s_ed[m * kVerifySlots * kVerifyTileRows + s * kVerifyTileRows + local_row] = r8 * rw;
                }
            }
        }
    }
    const bool hc_post = (a.hc != 0ull);
    if (hc_post && (a.post == 0ull || a.comb == 0ull)) {
        if (tid == 0u) mark_status(a.status);
        return;
    }
    if (hc_post) {
        for (uint32_t i = tid; i < M * 4u; i += blockDim.x) {
            const uint32_t m = i >> 2, k = i & 3u;
            s_post[i] = ld_nt_f32(gptr<const float>(a.post + static_cast<uint64_t>(m) * 16u) + k);
        }
        for (uint32_t i = tid; i < M * 16u; i += blockDim.x) {
            const uint32_t m = i >> 4, j = i & 15u;
            s_comb[i] = ld_nt_f32(gptr<const float>(a.comb + static_cast<uint64_t>(m) * 64u) + j);
        }
    }
    __syncthreads();

    bool ar_bad = (ar.out == 0ull) || (ar.rx == 0ull) || (ar.flag == 0ull);
    for (uint32_t c = 0u; c < 3u; ++c)
        ar_bad = ar_bad || ar.peer_rx[c] == 0ull || ar.peer_flag[c] == 0ull;
    if (ar_bad) {
        if (tid == 0u) mark_status(a.status);
        return;
    }

    const uint32_t npairs = valid_rows >> 1;
    for (uint32_t m = 0u; m < M; ++m) {
        if (tid < npairs) {
            const uint32_t rl = tid << 1;
            const uint32_t eb = m * kVerifySlots * kVerifyTileRows;
            const float v0 = combine7(s_ed[eb + 0u * kVerifyTileRows + rl], s_ed[eb + 1u * kVerifyTileRows + rl],
                                      s_ed[eb + 2u * kVerifyTileRows + rl], s_ed[eb + 3u * kVerifyTileRows + rl],
                                      s_ed[eb + 4u * kVerifyTileRows + rl], s_ed[eb + 5u * kVerifyTileRows + rl],
                                      s_ed[eb + 6u * kVerifyTileRows + rl]);
            const float v1 = combine7(s_ed[eb + 0u * kVerifyTileRows + rl + 1u], s_ed[eb + 1u * kVerifyTileRows + rl + 1u],
                                      s_ed[eb + 2u * kVerifyTileRows + rl + 1u], s_ed[eb + 3u * kVerifyTileRows + rl + 1u],
                                      s_ed[eb + 4u * kVerifyTileRows + rl + 1u], s_ed[eb + 5u * kVerifyTileRows + rl + 1u],
                                      s_ed[eb + 6u * kVerifyTileRows + rl + 1u]);
            vegajet::bar0::push_pair_3(ar, m * kVerifyDim + r0 + rl, v0, v1);
        }
    }
    if (!vegajet::bar0::publish_and_wait<true>(ar, tile, tid, reinterpret_cast<uint32_t*>(a.status))) return;

    const uint32_t pairs_row = ar_row_stride(ar) >> 1;
    const uint64_t bank_p = static_cast<uint64_t>(ar.epoch & 1u) * ar.n * pairs_row;
    const GPtr<const uint32_t> rx = gptr<const uint32_t>(ar.rx) + bank_p;
    GPtr<float> outp = gptr<float>(ar.out);
    const uint32_t p0 = r0 >> 1;
    for (uint32_t m = 0u; m < M; ++m) {
        if (tid < npairs) {
            const uint64_t off = static_cast<uint64_t>(m) * (kVerifyDim >> 1) + p0 + tid;
            const uint32_t w0 = nt_load_u32(rx + off);
            const uint32_t w1 = nt_load_u32(rx + pairs_row + off);
            const uint32_t w2 = nt_load_u32(rx + 2ull * pairs_row + off);
            const uint32_t r = r0 + (tid << 1);
            const uint64_t oi = static_cast<uint64_t>(m) * kVerifyDim + r;
            const float f0 = wire_reduce3(w0, w1, w2, 0u);
            const float f1 = wire_reduce3(w0, w1, w2, 1u);
            outp[oi] = f0;
            outp[oi + 1u] = f1;
            if (!hc_post) continue;
            GPtr<float> hcp = gptr<float>(a.hc + static_cast<uint64_t>(m) * (16ull * kVerifyDim));
#pragma unroll 1
            for (uint32_t e = 0u; e < 2u; ++e) {
                const uint32_t rr = r + e;
                const float fv = (e == 0u) ? f0 : f1;
                float res[4];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j)
                    res[j] = ld_nt_f32(hcp + static_cast<uint64_t>(j) * kVerifyDim + rr);
#pragma unroll 1
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const float pk = s_post[m * 4u + k];
                    const float c0 = s_comb[m * 16u + k], c1 = s_comb[m * 16u + 4u + k];
                    const float c2 = s_comb[m * 16u + 8u + k], c3 = s_comb[m * 16u + 12u + k];
                    hcp[static_cast<uint64_t>(k) * kVerifyDim + rr] =
                        hc_post_elem(fv, res[0], res[1], res[2], res[3], pk, c0, c1, c2, c3);
                }
            }
        }
    }
}
#endif  // VJ_VERIFY_MOE_V2

#undef VJ_VERIFY_TOK6

}  // namespace dev
}  // namespace vjverify

#if !defined(VJ_VERIFY_HELPERS_ONLY)
#if defined(__HIP_DEVICE_COMPILE__)
#define VJ_VERIFY_VGPR(n) __attribute__((amdgpu_num_vgpr(n)))
#else
#define VJ_VERIFY_VGPR(n)
#endif

#if !defined(VJ_VERIFY_MOE_V2)
#if !defined(VJ_VERIFY_MAXM) || (VJ_VERIFY_MAXM == 4)
extern "C" __global__ __launch_bounds__(1024, 1) VJ_VERIFY_VGPR(40)
void vj_verify_gu_m4(const vjverify::VerifyGuMArgs a) { vjverify::dev::gu_body<4u>(a); }
extern "C" __global__ __launch_bounds__(1024, 1) VJ_VERIFY_VGPR(40)
void vj_verify_down_m4(const vjverify::VerifyDownMArgs a) { vjverify::dev::down_body<4u>(a); }
#endif
#if !defined(VJ_VERIFY_MAXM) || (VJ_VERIFY_MAXM == 6)
extern "C" __global__ __launch_bounds__(1024, 1) VJ_VERIFY_VGPR(48)
void vj_verify_gu_m6(const vjverify::VerifyGuMArgs a) { vjverify::dev::gu_body<6u>(a); }
extern "C" __global__ __launch_bounds__(1024, 1) VJ_VERIFY_VGPR(48)
void vj_verify_down_m6(const vjverify::VerifyDownMArgs a) { vjverify::dev::down_body<6u>(a); }
#endif
#else
#if !defined(VJ_VERIFY_MAXM) || (VJ_VERIFY_MAXM == 4)
extern "C" __global__ __launch_bounds__(1024, 1) VJ_VERIFY_VGPR(40)
void vj_verify_gu_m4_v2(const vjverify::VerifyGuMArgs a) { vjverify::dev::gu_body_v2<4u>(a); }
extern "C" __global__ __launch_bounds__(1024, 1) VJ_VERIFY_VGPR(40)
void vj_verify_down_m4_v2(const vjverify::VerifyDownMArgs a) { vjverify::dev::down_body_v2_m4(a); }
#endif
#if !defined(VJ_VERIFY_MAXM) || (VJ_VERIFY_MAXM == 6)
extern "C" __global__ __launch_bounds__(1024, 1) VJ_VERIFY_VGPR(48)
void vj_verify_gu_m6_v2(const vjverify::VerifyGuMArgs a) { vjverify::dev::gu_body_v2<6u>(a); }
extern "C" __global__ __launch_bounds__(1024, 1) VJ_VERIFY_VGPR(48)
void vj_verify_down_m6_v2(const vjverify::VerifyDownMArgs a) { vjverify::dev::down_body<6u>(a); }
#endif
#endif
#undef VJ_VERIFY_VGPR
#endif  // !VJ_VERIFY_HELPERS_ONLY

#endif  // __HIP__ || __HIPCC__

#endif  // VJ_VERIFY_M_HIP
