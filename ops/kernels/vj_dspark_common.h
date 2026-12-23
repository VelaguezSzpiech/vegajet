// SPDX-License-Identifier: AGPL-3.0-only
// vj_dspark_common.h -- pieces shared by vj_dspark_markov_draft.hip and vj_verify_tropical_argmax_tp3.hip.
//
// Everything here is plain integer / float arithmetic marked VJ_HD (host+device) so the SAME code is executed by
//   * hipcc --offload-arch=gfx906   (device), and
//   * g++ through hip_emu            (CPU parity test, no GPU involved).
#pragma once
#include <stdint.h>

#if defined(__HIPCC__) || defined(VJ_HIP_EMU)
#define VJ_HD __host__ __device__ __forceinline__
#else
#define VJ_HD inline
#endif

namespace vjd {

constexpr uint32_t kMaxM        = 6u;    // verifier width: 1 anchor + up to 5 drafts (dspark_block_size = 5)
constexpr uint32_t kMaxBlock    = 8u;    // compile-time cap on dspark_block_size for fixed-size control blocks
constexpr uint32_t kTpRanks     = 3u;    // vocab shards / MI50s
constexpr uint32_t kMaxMarkovR  = 1024u; // LDS row buffer for the Markov embedding (dspark_markov_rank <= 1024, %8==0)

// ---------------------------------------------------------------- tropical (max, argmax) word
// One u64 per token == the ONLY thing that crosses BAR0:  hi32 = order-preserving float key, lo32 = ~id.
// Numeric max over u64  ==  (max value, LOWEST id on ties).  0 is never a valid word (used as "empty").
VJ_HD uint32_t f32_bits(float v) { union { float f; uint32_t u; } x; x.f = v; return x.u; }
VJ_HD float bits_f32(uint32_t u) { union { float f; uint32_t u; } x; x.u = u; return x.f; }

VJ_HD uint32_t ordered_key(float v) {
    uint32_t u = f32_bits(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) u = 0xff800000u;   // NaN sorts below everything (== -inf)
    if ((u << 1) == 0u) u = 0u;                             // -0.0 == +0.0
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
VJ_HD float key_to_f32(uint32_t k) { return bits_f32((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }

VJ_HD uint64_t pack_tropical(float v, uint32_t gid) {
    return (static_cast<uint64_t>(ordered_key(v)) << 32) | static_cast<uint64_t>(0xffffffffu - gid);
}
VJ_HD uint32_t tropical_id(uint64_t w)  { return 0xffffffffu - static_cast<uint32_t>(w); }
VJ_HD float    tropical_val(uint64_t w) { return key_to_f32(static_cast<uint32_t>(w >> 32)); }
VJ_HD uint64_t tropical_max(uint64_t a, uint64_t b) { return a > b ? a : b; }

// ------------------------------------------------------------------------------- bf16 / fp16 / fp4 / e8m0
VJ_HD float bf16_to_f32(uint16_t h) { return bits_f32(static_cast<uint32_t>(h) << 16); }

// e2m1: twice the value as a small integer {0,1,2,3,4,6,8,12} (magnitude), bit3 = sign.  value = x2 * 0.5.
VJ_HD int fp4_x2(uint32_t nib) {
    const int m = static_cast<int>(nib & 7u);
    const int t = (m < 4) ? m : (((m & 1) + 2) << ((m >> 1) - 1));
    return (nib & 8u) ? -t : t;
}
// e8m0 scale byte -> float (2^(e-127)); e==0 is the subnormal 2^-127, 255 is NaN in the format (never produced).
VJ_HD float e8m0_to_f32(uint32_t e) { return bits_f32(e ? (e << 23) : 0x00400000u); }

// ---------------------------------------------------------------------------------------- fp16 helpers
#if defined(__HIP_DEVICE_COMPILE__) && !defined(VJ_HIP_EMU)
typedef _Float16 vj_half2v __attribute__((ext_vector_type(2)));
VJ_HD float    f16_to_f32(uint16_t h) { return static_cast<float>(__builtin_bit_cast(_Float16, h)); }
VJ_HD uint16_t f32_to_f16(float v)    { return __builtin_bit_cast(uint16_t, static_cast<_Float16>(v)); }
// v_dot2_f32_f16: c + a.lo*b.lo + a.hi*b.hi  (a, b = packed half2 in u32)
VJ_HD float dot2_f16(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(vj_half2v, a), __builtin_bit_cast(vj_half2v, b), c, false);
}
#else
VJ_HD float f16_to_f32(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16; uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu, u;
    if (e == 0u) {
        if (m == 0u) u = s;
        else { e = 127u - 15u + 1u; while (!(m & 0x400u)) { m <<= 1; --e; } m &= 0x3ffu; u = s | (e << 23) | (m << 13); }
    } else if (e == 31u) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    return bits_f32(u);
}
VJ_HD uint16_t f32_to_f16(float v) {                       // round-to-nearest-even (matches v_cvt_f16_f32)
    const uint32_t u = f32_bits(v), s = (u >> 16) & 0x8000u; const int e = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (((u >> 23) & 0xffu) == 0xffu) return static_cast<uint16_t>(s | 0x7c00u | (m ? 0x200u : 0u));
    if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(s);
        m |= 0x800000u; const int sh = 14 - e; uint32_t r = m >> sh; const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return static_cast<uint16_t>(s | r);
    }
    uint32_t r = (static_cast<uint32_t>(e) << 10) | (m >> 13); const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return static_cast<uint16_t>(s | r);
}
VJ_HD float dot2_f16(uint32_t a, uint32_t b, float c) {
    return c + f16_to_f32(static_cast<uint16_t>(a)) * f16_to_f32(static_cast<uint16_t>(b))
             + f16_to_f32(static_cast<uint16_t>(a >> 16)) * f16_to_f32(static_cast<uint16_t>(b >> 16));
}
#endif

// -------------------------------------------------------------------------- confidence truncation rule
// conf = raw confidence logit of draft token i+1 (reference DSparkConfidenceHead).  p = sigmoid(conf).
// p < p_min  <=>  conf < logit(p_min); comparing logits avoids an exp on the critical path.
// Returns true when the tail starting at draft token i+1 must be dropped.
VJ_HD bool conf_cuts_tail(float conf, float logit_pmin) { return conf < logit_pmin; }

// ------------------------------------------------------------------------------------- Gumbel-max sampling
// argmax(logit * inv_t + G) with G = -log(-log(u)) is an exact sample from softmax(logit * inv_t) (Gumbel-max trick,
// same law as model.py sample()); the counter-based hash makes it reproducible and identical on every shard.
VJ_HD uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
VJ_HD float uniform_open01(uint32_t seed, uint32_t slot, uint32_t gid) {
    const uint32_t h = hash_u32(hash_u32(seed ^ (slot * 0x9e3779b9u)) ^ gid);
    return (static_cast<float>(h >> 8) + 0.5f) * (1.0f / 16777216.0f);  // (0,1) exclusive
}

// control block shared by drafter + verifier of ONE rank (device memory; host zeroes it once per block).
struct DraftCtl {
    uint32_t stop;          // 1 => tail truncated, remaining Markov steps are skipped on-device
    uint32_t n_keep;        // number of draft tokens kept (initialised to block_size by init kernel)
    uint32_t status;        // bit0: peer-mailbox spin timeout, bit1: bad arguments
    uint32_t done[kMaxBlock];   // last-block-done counters per Markov step
    float    cum_p;         // running product of per-position acceptance probabilities (mode 'cum')
    float    conf[kMaxBlock];   // raw confidence logits (debug / host visibility)
    uint32_t ids[kMaxBlock + 1]; // ids[0] = anchor (last accepted token), ids[i+1] = resolved draft token i+1
    uint32_t pad;
};

}  // namespace vjd
