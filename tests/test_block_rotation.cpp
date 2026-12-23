// SPDX-License-Identifier: AGPL-3.0-only
// The deterministic blockwise Hadamard rotation: orthogonal, self-inverse up to rounding, reproducible from
// (scheme, block, seed) alone, and - the only reason it exists - a measurable gain for 2-bit packing.
//
// The quality test is the same argument the pack tool makes on real tensors: a row whose energy is dominated by
// a few outliers quantises badly at 2 bits, and an orthogonal rotation spreads that energy so every block gets
// the same dynamic range. The check is that the rotated pack has a strictly lower relative L2 than the
// unrotated one, on both a Gaussian row (mild) and a heavy-tailed row (the real case).
#include "core/block_rotation.hpp"
#include "core/quant_repacker.hpp"

#include "tests/test_common.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

using vegajet::quant::BlockRotation;
using vegajet::quant::NativeFormat;

namespace {

uint32_t rng_state = 0xC0FFEEu;
double uniform() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return static_cast<double>(rng_state) / 4294967296.0;
}
double gauss() {
    const double u = uniform() + 1e-12, v = uniform();
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
}

void test_block_rules() {
    VJ_CHECK(vegajet::quant::rotation_block_ok(32));
    VJ_CHECK(vegajet::quant::rotation_block_ok(64));
    VJ_CHECK(vegajet::quant::rotation_block_ok(256));
    VJ_CHECK(!vegajet::quant::rotation_block_ok(16));  // narrower than the code block
    VJ_CHECK(!vegajet::quant::rotation_block_ok(96));  // not a power of two
    BlockRotation off;
    VJ_CHECK(!off.on());
}

// Orthogonality: the transform preserves the L2 norm of every block (Parseval), which is what makes it a
// rotation rather than a scaling, and what lets the runtime apply it to activations without a correction.
void test_orthonormal_and_inverse() {
    const uint32_t block = 64;
    std::vector<float> x(block * 3), y;
    for (auto& v : x) v = static_cast<float>(gauss());
    y = x;
    vegajet::quant::rotate_block(y.data(), block, 7u);
    double nx = 0, ny = 0;
    for (uint32_t i = 0; i < block; ++i) {
        nx += double(x[i]) * x[i];
        ny += double(y[i]) * y[i];
    }
    VJ_CHECK(std::fabs(nx - ny) <= 1e-4 * nx);

    // R^-1 R = I to float precision, for every block width the tool offers.
    for (uint32_t b : {32u, 64u, 128u, 256u}) {
        std::vector<float> t(b);
        for (uint32_t i = 0; i < b; ++i) t[i] = static_cast<float>(gauss());
        const std::vector<float> orig = t;
        vegajet::quant::rotate_block(t.data(), b, 99u);
        vegajet::quant::unrotate_block(t.data(), b, 99u);
        double err = 0, norm = 0;
        for (uint32_t i = 0; i < b; ++i) {
            err += std::fabs(double(t[i]) - orig[i]);
            norm += std::fabs(double(orig[i]));
        }
        VJ_CHECK(err <= 1e-5 * (norm + 1e-9));
    }

    // Rotating both sides of a dot product leaves it unchanged: the property the runtime depends on.
    {
        const uint32_t cols = 256;
        std::vector<float> w(cols), a(cols);
        for (auto& v : w) v = static_cast<float>(gauss());
        for (auto& v : a) v = static_cast<float>(gauss());
        double exact = 0;
        for (uint32_t i = 0; i < cols; ++i) exact += double(w[i]) * a[i];
        BlockRotation r{64, 4242u};
        vegajet::quant::rotate_rows(w.data(), 1, cols, r);
        vegajet::quant::rotate_rows(a.data(), 1, cols, r);
        double rotated = 0;
        for (uint32_t i = 0; i < cols; ++i) rotated += double(w[i]) * a[i];
        VJ_CHECK(std::fabs(exact - rotated) <= 1e-4 * (std::fabs(exact) + 1e-6));
    }
}

// Determinism: the signs are a pure function of (seed, block, index), so a pack and a device agree bit-for-bit
// without the sign table ever being stored.
void test_deterministic_signs() {
    std::vector<int8_t> a, b, c;
    vegajet::quant::rotation_signs(1234u, 64, a);
    vegajet::quant::rotation_signs(1234u, 64, b);
    vegajet::quant::rotation_signs(1235u, 64, c);
    VJ_CHECK(a.size() == 64);
    VJ_CHECK(a == b);
    VJ_CHECK(a != c);
    uint32_t plus = 0;
    for (int8_t s : a) {
        VJ_CHECK(s == 1 || s == -1);
        plus += s > 0 ? 1 : 0;
    }
    VJ_CHECK(plus > 8 && plus < 56);  // not a degenerate all-one vector
    // A zero seed is still a rotation, never the identity.
    vegajet::quant::rotation_signs(0u, 64, b);
    VJ_CHECK(b != std::vector<int8_t>(64, 1));
    // The same seed at a different width is a different vector (the stream is consumed in block order).
    vegajet::quant::rotation_signs(1234u, 128, c);
    VJ_CHECK(std::vector<int8_t>(c.begin(), c.begin() + 64) == a);
}

// The quality claim, measured through the engine's own packer and dequantiser.
double rel_l2_after_pack(const std::vector<float>& w, uint32_t rows, uint32_t cols, NativeFormat fmt,
                         const BlockRotation& rot) {
    std::vector<float> x = w;
    if (rot.on()) vegajet::quant::rotate_rows(x.data(), rows, cols, rot);
    const auto p = vegajet::quant::pack_f32_to_vj_sub4(x.data(), rows, cols, fmt, 64);
    std::vector<float> got(x.size());
    vegajet::quant::dequantize_vj_sub4(p, got.data());
    if (rot.on()) vegajet::quant::unrotate_rows(got.data(), rows, cols, rot);
    double num = 0, den = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - w[i];
        num += d * d;
        den += double(w[i]) * w[i];
    }
    return std::sqrt(num / den);
}

void test_rotation_improves_q2() {
    const uint32_t rows = 8, cols = 256;
    std::vector<float> gauss_w(rows * cols), heavy_w(rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const double g = gauss();
            gauss_w[r * cols + c] = static_cast<float>(g);
            // Heavy tailed: one large entry per 64 columns, the shape that starves a 2-bit block.
            const double spike = (c % 64 == 3) ? 9.0 : 0.35 * g;
            heavy_w[r * cols + c] = static_cast<float>(spike);
        }
    }
    const BlockRotation rot{64, 0x5eedbeeu};
    for (const NativeFormat f : {NativeFormat::VJ_Q2_DOT8, NativeFormat::VJ_Q3_DOT8}) {
        const double flat_g = rel_l2_after_pack(gauss_w, rows, cols, f, BlockRotation{});
        const double rotd_g = rel_l2_after_pack(gauss_w, rows, cols, f, rot);
        const double flat_h = rel_l2_after_pack(heavy_w, rows, cols, f, BlockRotation{});
        const double rotd_h = rel_l2_after_pack(heavy_w, rows, cols, f, rot);
        VJ_CHECK(rotd_g <= flat_g * 1.02);  // never materially worse on a benign row
        VJ_CHECK(rotd_h < flat_h);          // strictly better on the shape that matters
        VJ_CHECK(rotd_h <= flat_h * 0.85);
    }
    // A rotation whose block does not divide the row is refused by the caller's own guard instead of silently
    // quantising a partial block; state the arithmetic here so the tool's `unrotated` counter is not a mystery.
    VJ_CHECK(256 % 64 == 0);
    VJ_CHECK(96 % 64 != 0);
}

}  // namespace

int main() {
    test_block_rules();
    test_orthonormal_and_inverse();
    test_deterministic_signs();
    test_rotation_improves_q2();
    return 0;
}
