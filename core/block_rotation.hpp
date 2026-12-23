// SPDX-License-Identifier: AGPL-3.0-only
// Deterministic blockwise Hadamard rotation for sub-4-bit packing, and the metadata that reproduces it.
//
// A weight row quantised at 2 bits lives or dies by its block statistics: a group of 64 values whose dynamic
// range is dominated by one outlier spends most of its four codes on that outlier. An orthogonal rotation
// makes every block look like the same isotropic cloud, so no block is starved - the classic incoherence
// argument (QuaRot / QuIP), applied here at the metadata group granularity.
//
// The transform is a signed Hadamard matrix R = H * D, block-diagonal over `block` consecutive columns:
//   D  - one deterministic +/-1 per column, drawn from a xorshift32 stream seeded by `seed`
//   H  - the orthonormal (1/sqrt(block)) Walsh-Hadamard matrix, in place, Fast Walsh-Hadamard Transform
// R is orthogonal and H, D are involutions, so the exact inverse is the same two steps in reverse order.
// Applying R to a weight row and R to the activation vector leaves the projection unchanged,
//     (R w)^T (R x) = w^T R^T R x = w^T x,
// which is why the runtime needs only the same seed and block size - not the sign vector itself. The manifest
// stores scheme, block and seed, and both sides derive the identical signs from them.
//
// Determinism is a hard requirement: the signs are a pure function of (seed, block, index) with integer-only
// arithmetic, so the same pack always produces the same codes and a device can reproduce them bit-for-bit.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vegajet::quant {

// Named so a manifest can state which rule produced the signs. A change to the stream is a new scheme name,
// never a silent drift.
inline constexpr const char* kBlockRotationScheme = "fwht-sign-v1";

// A rotation as it is recorded in a pack. `block` = 0 means "no rotation".
struct BlockRotation {
    uint32_t block = 0;
    uint32_t seed = 0;
    bool on() const { return block > 0; }
};

inline bool rotation_equal(const BlockRotation& a, const BlockRotation& b) {
    return a.block == b.block && a.seed == b.seed;
}

// A block must be a power of two (the FWHT's own requirement) and at least 32 wide (the sub-4-bit code block),
// so a rotation never splits a quantisation block.
inline bool rotation_block_ok(uint64_t block) {
    return block >= 32 && (block & (block - 1)) == 0;
}

// The xorshift32 stream that draws the signs. seed 0 maps to the golden-ratio constant so a zero seed is still
// a rotation (and never the identity).
inline uint32_t rotation_state_init(uint32_t seed) { return seed ? seed : 0x9E3779B9u; }

inline uint32_t rotation_step(uint32_t s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

// The +/-1 column signs of one block. Callers derive this once per block size and reuse it per row.
inline void rotation_signs(uint32_t seed, uint32_t block, std::vector<int8_t>& out) {
    out.resize(block);
    uint32_t s = rotation_state_init(seed);
    for (uint32_t i = 0; i < block; ++i) {
        s = rotation_step(s);
        out[i] = (s & 1u) ? static_cast<int8_t>(-1) : static_cast<int8_t>(1);
    }
}

// In-place orthonormal Walsh-Hadamard transform of `n` (a power of two) values: self-inverse.
inline void fwht_orthonormal(float* x, uint32_t n) {
    for (uint32_t h = 1; h < n; h <<= 1) {
        for (uint32_t i = 0; i < n; i += h << 1) {
            for (uint32_t j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

// R x: signs, then the Hadamard transform. Applied to a weight row at pack time and to an activation vector at
// run time, which is what keeps the projection unchanged.
inline void rotate_block(float* x, uint32_t block, uint32_t seed) {
    std::vector<int8_t> signs;
    rotation_signs(seed, block, signs);
    for (uint32_t i = 0; i < block; ++i) x[i] *= static_cast<float>(signs[i]);
    fwht_orthonormal(x, block);
}

// R^-1 x = D H x: the same two steps in the opposite order. Exact up to float rounding (each step is an
// orthogonal map), which is what a verification pass measures.
inline void unrotate_block(float* x, uint32_t block, uint32_t seed) {
    fwht_orthonormal(x, block);
    std::vector<int8_t> signs;
    rotation_signs(seed, block, signs);
    for (uint32_t i = 0; i < block; ++i) x[i] *= static_cast<float>(signs[i]);
}

// Row-major [rows, cols] apply / undo. `cols` must be a multiple of the block; the caller sizes the block.
inline void rotate_rows(float* x, uint32_t rows, uint32_t cols, const BlockRotation& r) {
    if (!r.on()) return;
    std::vector<int8_t> signs;
    rotation_signs(r.seed, r.block, signs);
    for (uint32_t row = 0; row < rows; ++row) {
        float* p = x + static_cast<size_t>(row) * cols;
        for (uint32_t c = 0; c < cols; c += r.block) {
            float* b = p + c;
            for (uint32_t i = 0; i < r.block; ++i) b[i] *= static_cast<float>(signs[i]);
            fwht_orthonormal(b, r.block);
        }
    }
}

inline void unrotate_rows(float* x, uint32_t rows, uint32_t cols, const BlockRotation& r) {
    if (!r.on()) return;
    std::vector<int8_t> signs;
    rotation_signs(r.seed, r.block, signs);
    for (uint32_t row = 0; row < rows; ++row) {
        float* p = x + static_cast<size_t>(row) * cols;
        for (uint32_t c = 0; c < cols; c += r.block) {
            float* b = p + c;
            fwht_orthonormal(b, r.block);
            for (uint32_t i = 0; i < r.block; ++i) b[i] *= static_cast<float>(signs[i]);
        }
    }
}

}  // namespace vegajet::quant
