// SPDX-License-Identifier: AGPL-3.0-only
// Host-side helpers and exact CPU mirrors for VJ_DS41_VERIFY_ZERO_HOST=1.
//
// The zero-host verify path avoids uploading full FP32 HC/engram images every step:
//   * token embeddings: upload only the raw ggml Q8_0 row bytes (34 B / 32 cols) and let
//     vj_ds41_verify_seed_q8 expand them exactly into x/res/hc/premix on the GPU;
//   * DS41 Engram rows: upload only the assembled 264-byte (256 fp8 + 8 e8m0 scales) rows
//     and let vj_ds41_verify_enraw decode them into $en<layer> exactly like the host path.
// The functions below are the byte-exact CPU reference of those two decoders so unit tests
// can verify bit parity against DecoderRegistry / decode_row_bf16 without a GPU.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace vegajet::vmengine::zerohost {

inline constexpr uint32_t kQ8BlockElems = 32u;
inline constexpr uint32_t kQ8BlockBytes = 34u;
inline constexpr uint32_t kEngramScaleBlock = 32u;

inline constexpr uint64_t q8_row_bytes(uint64_t cols) { return cols / kQ8BlockElems * kQ8BlockBytes; }

inline float fp16_to_f32_bits(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0x1fu) {
        uint32_t u = sign | 0x7f800000u | (m << 13);
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    if (e == 0u) {
        if (m == 0u) {
            uint32_t u = sign;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        }
        e = 113u;
        while ((m & 0x400u) == 0u) { m <<= 1u; --e; }
        uint32_t u = sign | (e << 23) | ((m & 0x3ffu) << 13);
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    uint32_t u = sign | ((e + 112u) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Exact mirror of vj_ds41_verify_seed_q8: out[i] = float(int8 code) * fp16_to_f32(scale).
inline void decode_q8_row_kernel_ref(const uint8_t* row, uint64_t cols, float* out) {
    const uint64_t blocks = cols / kQ8BlockElems;
    for (uint64_t b = 0; b < blocks; ++b) {
        const uint8_t* blk = row + b * kQ8BlockBytes;
        const uint16_t dh = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
        const float d = fp16_to_f32_bits(dh);
        for (uint32_t j = 0; j < kQ8BlockElems; ++j) {
            const int8_t q = static_cast<int8_t>(blk[2u + j]);
            out[b * kQ8BlockElems + j] = static_cast<float>(q) * d;
        }
    }
}

inline float e4m3_to_f32_ref(uint8_t x) {
    const uint8_t ax = x & 0x7fu;
    if (ax == 0x7fu) {
        const uint32_t u = 0x7fc00000u;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    const uint32_t exp = (ax >> 3) & 0x0fu;
    const uint32_t man = ax & 0x07u;
    uint32_t u;
    if (exp == 0u) {
        const float v = static_cast<float>(man) * (1.0f / 512.0f);
        std::memcpy(&u, &v, 4);
        u |= uint32_t(x & 0x80u) << 24;
    } else {
        u = (uint32_t(x & 0x80u) << 24) | ((exp + 120u) << 23) | (man << 20);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float e8m0_to_f32_ref(uint8_t e) {
    uint32_t u;
    if (e == 0xffu) u = 0x7fc00000u;
    else if (e == 0u) u = 0x00400000u;
    else u = uint32_t(e) << 23;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne_ref(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) return 0xffffu;
        return static_cast<uint16_t>(u >> 16);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Exact mirror of vj_ds41_verify_enraw: raw row = dim fp8 bytes then ceil(dim/32) e8m0 bytes;
// output is BF16-rounded value widened to FP32 (the host rows_batch() bit pattern).
inline void decode_engram_row_kernel_ref(const uint8_t* row, uint64_t row_bytes, uint32_t dim, float* out) {
    const uint64_t scale_off = dim;
    if (row_bytes < scale_off + (dim + kEngramScaleBlock - 1u) / kEngramScaleBlock) return;
    for (uint32_t d = 0; d < dim; ++d) {
        const float prod = e4m3_to_f32_ref(row[d]) * e8m0_to_f32_ref(row[scale_off + (d >> 5)]);
        const uint32_t bits = uint32_t(f32_to_bf16_rne_ref(prod)) << 16;
        std::memcpy(out + d, &bits, 4);
    }
}

inline uint32_t premix_word(uint32_t stream) { return stream ? 0u : 0x3f800000u; }

}  // namespace vegajet::vmengine::zerohost
