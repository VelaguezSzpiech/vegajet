// SPDX-License-Identifier: AGPL-3.0-only
// Lossless GGML block decoders & GPU repackers for unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL:
//   - Q8_0 (34 B / 32)   -> aligned kWFmtQ8  (wq[K] + wd[K/32] fp16)
//   - Q4_K (144 B / 256) -> aligned kWFmtQ4K (wq[K/2] + wd[K/32] half2(d, -m))
//   - Q5_K (176 B / 256) -> aligned kWFmtQ5K (wq[K/2] + wh[K/8] + wd[K/32] half2(d, -m))
//   - Q6_K (210 B / 256) -> aligned kWFmtQ6K (wq[K/2] + wh[K/4] + wd[K/32] half2(d0, d1))
//   - IQ4_NL (18 B / 32) -> exact fp32 row decode (for host token_embd lookup)
//   - Q8_0 row decode    -> exact fp32 row decode (for host PLE table lookup)
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

#include "ops/kernels/q4/q4_abi.hpp"
#include "tools/q4/q4_quant.hpp"

namespace vegajet::q4 {

inline uint32_t pack_half2(float lo, float hi) {
    return uint32_t(f32_to_f16(lo)) | (uint32_t(f32_to_f16(hi)) << 16);
}

// Decode 12 packed 6-bit scale/min bytes of Q4_K / Q5_K -> 8 scales[0..7], 8 mins[0..7].
inline void decode_k4_scales(const uint8_t* sc12, uint8_t s[8], uint8_t m[8]) {
    for (int j = 0; j < 4; ++j) {
        s[j] = sc12[j] & 63u;
        m[j] = sc12[j + 4] & 63u;
    }
    for (int j = 0; j < 4; ++j) {
        s[j + 4] = (sc12[j + 8] & 15u) | ((sc12[j] >> 6) << 4);
        m[j + 4] = (sc12[j + 8] >> 4)  | ((sc12[j + 4] >> 6) << 4);
    }
}

// Pack 32 low-4-bit nibbles q[0..31] into 16 bytes in our exact GPU nibble-paired layout:
// For each 8-weight subblock sb=0..3, byte b=0..3 = (q[sb*8 + b + 4] << 4) | (q[sb*8 + b] & 15).
inline void pack_nibble32(const uint8_t q32[32], uint8_t dst16[16]) {
    for (int sb = 0; sb < 4; ++sb) {
        for (int b = 0; b < 4; ++b) {
            dst16[sb * 4 + b] = uint8_t(((q32[sb * 8 + b + 4] & 0xFu) << 4) | (q32[sb * 8 + b] & 0xFu));
        }
    }
}

// Pack 32 high-bits (bit 4 of q[0..31]) for Q5_K into 1 uint32_t:
// Byte b (0..3) bit k (0..7) = high bit of sdot4 call k, lane b:
//   call 0: q[0..3], call 1: q[4..7], call 2: q[8..11], call 3: q[12..15],
//   call 4: q[16..19], call 5: q[20..23], call 6: q[24..27], call 7: q[28..31].
inline uint32_t pack_q5_hi32(const uint8_t q32[32]) {
    uint8_t bytes[4] = {0, 0, 0, 0};
    for (int k = 0; k < 8; ++k) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t bit = (q32[k * 4 + b] >> 4) & 1u;
            bytes[b] |= uint8_t(bit << k);
        }
    }
    uint32_t out;
    std::memcpy(&out, bytes, 4);
    return out;
}

// Pack 16 high-2-bit pairs (bits 4..5 of q[0..15]) for Q6_K into 1 uint32_t:
// Byte b (0..3) bits (2k, 2k+1) = top 2 bits of sdot4 call k (0..3), lane b.
inline uint32_t pack_q6_hi16(const uint8_t q16[16]) {
    uint8_t bytes[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; ++k) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t hi2 = (q16[k * 4 + b] >> 4) & 3u;
            bytes[b] |= uint8_t(hi2 << (2 * k));
        }
    }
    uint32_t out;
    std::memcpy(&out, bytes, 4);
    return out;
}

// Repack one row of K elements (K % 32 == 0) from GGML Q8_0 (34 B/32) -> aligned Q8 (wq[K], wd[K/32]).
inline void repack_row_q8_0(const uint8_t* src, uint32_t K, uint8_t* dst_wq, uint16_t* dst_wd) {
    const uint32_t nb = K / 32u;
    for (uint32_t g = 0; g < nb; ++g) {
        const uint8_t* blk = src + size_t(g) * 34u;
        uint16_t d;
        std::memcpy(&d, blk, 2);
        dst_wd[g] = d;
        std::memcpy(dst_wq + size_t(g) * 32u, blk + 2, 32);
    }
}

// Repack one row of K elements (K % 256 == 0) from GGML Q4_K (144 B/256) -> aligned Q4K (wq[K/2], wd[K/32]).
inline void repack_row_q4_k(const uint8_t* src, uint32_t K, uint8_t* dst_wq, uint32_t* dst_wd) {
    const uint32_t nsb = K / 256u;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = src + size_t(sb) * 144u;
        uint16_t d16, dm16;
        std::memcpy(&d16, blk, 2);
        std::memcpy(&dm16, blk + 2, 2);
        const float d = f16_to_f32(d16);
        const float dmin = f16_to_f32(dm16);
        uint8_t sc[8], mn[8];
        decode_k4_scales(blk + 4, sc, mn);
        const uint8_t* qs = blk + 16;
        // GGML Q4_K: 4 chunks of 64 weights (32 bytes each): low nibbles = first 32, high nibbles = next 32.
        for (int c = 0; c < 4; ++c) {
            uint8_t q_lo[32], q_hi[32];
            for (int i = 0; i < 32; ++i) {
                const uint8_t byte = qs[c * 32 + i];
                q_lo[i] = byte & 0xFu;
                q_hi[i] = byte >> 4;
            }
            const uint32_t g0 = sb * 8u + uint32_t(c * 2);
            const uint32_t g1 = g0 + 1u;
            pack_nibble32(q_lo, dst_wq + size_t(g0) * 16u);
            pack_nibble32(q_hi, dst_wq + size_t(g1) * 16u);
            dst_wd[g0] = pack_half2(d * float(sc[c * 2]), -(dmin * float(mn[c * 2])));
            dst_wd[g1] = pack_half2(d * float(sc[c * 2 + 1]), -(dmin * float(mn[c * 2 + 1])));
        }
    }
}

// Repack one row of K elements (K % 256 == 0) from GGML Q5_K (176 B/256) -> aligned Q5K (wq[K/2], wh[K/8], wd[K/32]).
inline void repack_row_q5_k(const uint8_t* src, uint32_t K, uint8_t* dst_wq, uint32_t* dst_wh, uint32_t* dst_wd) {
    const uint32_t nsb = K / 256u;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = src + size_t(sb) * 176u;
        uint16_t d16, dm16;
        std::memcpy(&d16, blk, 2);
        std::memcpy(&dm16, blk + 2, 2);
        const float d = f16_to_f32(d16);
        const float dmin = f16_to_f32(dm16);
        uint8_t sc[8], mn[8];
        decode_k4_scales(blk + 4, sc, mn);
        const uint8_t* qh = blk + 16; // 32 bytes: bit j (0..7) of qh[i] is high bit of group j, elem i
        const uint8_t* qs = blk + 48; // 128 bytes: same 4 chunks of 32 bytes as Q4_K
        for (int c = 0; c < 4; ++c) {
            uint8_t q0[32], q1[32];
            for (int i = 0; i < 32; ++i) {
                const uint8_t byte = qs[c * 32 + i];
                const uint8_t h0 = (qh[i] >> (c * 2)) & 1u;
                const uint8_t h1 = (qh[i] >> (c * 2 + 1)) & 1u;
                q0[i] = uint8_t((byte & 0xFu) | (h0 << 4));
                q1[i] = uint8_t((byte >> 4)   | (h1 << 4));
            }
            const uint32_t g0 = sb * 8u + uint32_t(c * 2);
            const uint32_t g1 = g0 + 1u;
            pack_nibble32(q0, dst_wq + size_t(g0) * 16u);
            pack_nibble32(q1, dst_wq + size_t(g1) * 16u);
            dst_wh[g0] = pack_q5_hi32(q0);
            dst_wh[g1] = pack_q5_hi32(q1);
            dst_wd[g0] = pack_half2(d * float(sc[c * 2]), -(dmin * float(mn[c * 2])));
            dst_wd[g1] = pack_half2(d * float(sc[c * 2 + 1]), -(dmin * float(mn[c * 2 + 1])));
        }
    }
}

// Repack one row of K elements (K % 256 == 0) from GGML Q6_K (210 B/256) -> aligned Q6K (wq[K/2], wh[K/4], wd[K/32]).
// dst_wh has 2 uint32_t per 32-elem group (uint2: x=first 16, y=second 16).
inline void repack_row_q6_k(const uint8_t* src, uint32_t K, uint8_t* dst_wq, uint32_t* dst_wh, uint32_t* dst_wd) {
    const uint32_t nsb = K / 256u;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = src + size_t(sb) * 210u;
        const uint8_t* ql = blk;          // 128 bytes
        const uint8_t* qh = blk + 128;    // 64 bytes
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192); // 16 int8 scales
        uint16_t d16;
        std::memcpy(&d16, blk + 208, 2);
        const float d = f16_to_f32(d16);

        // Decode all 256 unsigned 6-bit values q[0..255] in [0..63] exactly as ggml Q6_K
        uint8_t q[256];
        for (int half = 0; half < 2; ++half) {
            const uint8_t* qlh = ql + half * 64;
            const uint8_t* qhh = qh + half * 32;
            uint8_t* dst = q + half * 128;
            for (int l = 0; l < 32; ++l) {
                dst[l +  0] = uint8_t((qlh[l]      & 0xFu) | (((qhh[l] >> 0) & 3u) << 4));
                dst[l + 32] = uint8_t((qlh[l + 32] & 0xFu) | (((qhh[l] >> 2) & 3u) << 4));
                dst[l + 64] = uint8_t((qlh[l]      >> 4)   | (((qhh[l] >> 4) & 3u) << 4));
                dst[l + 96] = uint8_t((qlh[l + 32] >> 4)   | (((qhh[l] >> 6) & 3u) << 4));
            }
        }
        // Pack 8 groups of 32 weights (each = two 16-elem sub-blocks with scales sc[2g], sc[2g+1])
        for (uint32_t g = 0; g < 8u; ++g) {
            const uint32_t g_abs = sb * 8u + g;
            const uint8_t* q32 = q + g * 32u;
            pack_nibble32(q32, dst_wq + size_t(g_abs) * 16u);
            dst_wh[size_t(g_abs) * 2u + 0u] = pack_q6_hi16(q32);
            dst_wh[size_t(g_abs) * 2u + 1u] = pack_q6_hi16(q32 + 16u);
            dst_wd[g_abs] = pack_half2(d * float(sc[2 * g]), d * float(sc[2 * g + 1]));
        }
    }
}

// Exact GGML IQ4_NL row decode (18 B/32) -> float32 (for host token_embd lookup).
inline void decode_row_iq4_nl(const uint8_t* src, uint32_t K, float* dst) {
    static constexpr int8_t kNl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const uint32_t nb = K / 32u;
    for (uint32_t g = 0; g < nb; ++g) {
        const uint8_t* blk = src + size_t(g) * 18u;
        uint16_t d16;
        std::memcpy(&d16, blk, 2);
        const float d = f16_to_f32(d16);
        const uint8_t* qs = blk + 2;
        for (int i = 0; i < 16; ++i) {
            dst[g * 32u + i]      = d * float(kNl[qs[i] & 0xFu]);
            dst[g * 32u + i + 16] = d * float(kNl[qs[i] >> 4]);
        }
    }
}

// Exact GGML Q8_0 row decode (34 B/32) -> float32 (for host PLE n-gram table lookup).
inline void decode_row_q8_0(const uint8_t* src, uint32_t K, float* dst) {
    const uint32_t nb = K / 32u;
    for (uint32_t g = 0; g < nb; ++g) {
        const uint8_t* blk = src + size_t(g) * 34u;
        uint16_t d16;
        std::memcpy(&d16, blk, 2);
        const float d = f16_to_f32(d16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (int i = 0; i < 32; ++i) dst[g * 32u + i] = d * float(qs[i]);
    }
}

// Exact GGML float32 reference decoders for unit testing Q4_K, Q5_K, Q6_K repackers!
inline void decode_row_q4_k_f32(const uint8_t* src, uint32_t K, float* dst) {
    const uint32_t nsb = K / 256u;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = src + size_t(sb) * 144u;
        uint16_t d16, dm16;
        std::memcpy(&d16, blk, 2); std::memcpy(&dm16, blk + 2, 2);
        const float d = f16_to_f32(d16), dmin = f16_to_f32(dm16);
        uint8_t sc[8], mn[8];
        decode_k4_scales(blk + 4, sc, mn);
        const uint8_t* qs = blk + 16;
        for (int c = 0; c < 4; ++c) {
            const float d0 = d * sc[c * 2], m0 = dmin * mn[c * 2];
            const float d1 = d * sc[c * 2 + 1], m1 = dmin * mn[c * 2 + 1];
            for (int i = 0; i < 32; ++i) {
                dst[sb * 256u + c * 64u + i]      = d0 * float(qs[c * 32 + i] & 0xFu) - m0;
                dst[sb * 256u + c * 64u + 32 + i] = d1 * float(qs[c * 32 + i] >> 4)   - m1;
            }
        }
    }
}

inline void decode_row_q5_k_f32(const uint8_t* src, uint32_t K, float* dst) {
    const uint32_t nsb = K / 256u;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = src + size_t(sb) * 176u;
        uint16_t d16, dm16;
        std::memcpy(&d16, blk, 2); std::memcpy(&dm16, blk + 2, 2);
        const float d = f16_to_f32(d16), dmin = f16_to_f32(dm16);
        uint8_t sc[8], mn[8];
        decode_k4_scales(blk + 4, sc, mn);
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        for (int c = 0; c < 4; ++c) {
            const float d0 = d * sc[c * 2], m0 = dmin * mn[c * 2];
            const float d1 = d * sc[c * 2 + 1], m1 = dmin * mn[c * 2 + 1];
            for (int i = 0; i < 32; ++i) {
                const uint8_t q0 = uint8_t((qs[c * 32 + i] & 0xFu) | (((qh[i] >> (c * 2)) & 1u) << 4));
                const uint8_t q1 = uint8_t((qs[c * 32 + i] >> 4)   | (((qh[i] >> (c * 2 + 1)) & 1u) << 4));
                dst[sb * 256u + c * 64u + i]      = d0 * float(q0) - m0;
                dst[sb * 256u + c * 64u + 32 + i] = d1 * float(q1) - m1;
            }
        }
    }
}

inline void decode_row_q6_k_f32(const uint8_t* src, uint32_t K, float* dst) {
    const uint32_t nsb = K / 256u;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = src + size_t(sb) * 210u;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t d16; std::memcpy(&d16, blk + 208, 2);
        const float d = f16_to_f32(d16);
        for (int half = 0; half < 2; ++half) {
            const uint8_t* qlh = ql + half * 64;
            const uint8_t* qhh = qh + half * 32;
            const int8_t* sch = sc + half * 8;
            float* out = dst + sb * 256u + half * 128u;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = int((qlh[l]      & 0xFu) | (((qhh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = int((qlh[l + 32] & 0xFu) | (((qhh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = int((qlh[l]      >> 4)   | (((qhh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = int((qlh[l + 32] >> 4)   | (((qhh[l] >> 6) & 3u) << 4)) - 32;
                out[l +  0] = d * float(sch[is + 0]) * float(q1);
                out[l + 32] = d * float(sch[is + 2]) * float(q2);
                out[l + 64] = d * float(sch[is + 4]) * float(q3);
                out[l + 96] = d * float(sch[is + 6]) * float(q4);
            }
        }
    }
}

}  // namespace vegajet::q4
