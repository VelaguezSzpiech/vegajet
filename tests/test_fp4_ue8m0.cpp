// SPDX-License-Identifier: AGPL-3.0-only
// FP4 (E2M1) codes under UE8M0 block-32 scales: the arithmetic a block-FP4 checkpoint is decoded with.
//
// The reference tables here are derived from the format definitions, not from the decoder: E2M1 is
// sign(1) exponent(2, bias 1) mantissa(1), so its magnitudes are {0, .5, 1, 1.5, 2, 3, 4, 6}; UE8M0 is an
// unsigned 8-bit exponent, 2^(e-127), with 255 reserved. A decoder that disagrees with either table is wrong,
// and a decoder that cannot reproduce a code it just decoded is useless for a round trip.
#include "core/fp4_ue8m0.hpp"

#include "tests/test_common.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using vegajet::quant::NibbleOrder;

namespace {

// Independent reference: the four bits read as sign | exponent | mantissa.
float reference_e2m1(uint8_t code) {
    const int sign = (code >> 3) & 1;
    const int exp = (code >> 1) & 3;
    const int man = code & 1;
    float v = 0.0f;
    if (exp == 0) v = man * 0.5f;                 // subnormal: 0, 0.5
    else v = std::ldexp(1.0f + 0.5f * man, exp - 1);
    return sign ? -v : v;
}

void test_decode_tables() {
    for (int c = 0; c < 16; ++c) {
        const float got = vegajet::quant::fp4_e2m1_to_f32(static_cast<uint8_t>(c));
        const float want = reference_e2m1(static_cast<uint8_t>(c));
        VJ_CHECK(got == want);
    }
    // The largest representable magnitude is 6 and the smallest positive is 0.5.
    VJ_CHECK(vegajet::quant::fp4_e2m1_to_f32(0x7) == 6.0f);
    VJ_CHECK(vegajet::quant::fp4_e2m1_to_f32(0xF) == -6.0f);
    VJ_CHECK(vegajet::quant::fp4_e2m1_to_f32(0x1) == 0.5f);
    VJ_CHECK(vegajet::quant::fp4_e2m1_to_f32(0x0) == 0.0f);

    // UE8M0 covers 2^-127 .. 2^127 exactly and reserves 255.
    for (int e = 0; e < 255; ++e)
        VJ_CHECK(vegajet::quant::ue8m0_to_f32(static_cast<uint8_t>(e)) == std::ldexp(1.0f, e - 127));
    VJ_CHECK(std::isnan(vegajet::quant::ue8m0_to_f32(255)));
    VJ_CHECK(vegajet::quant::ue8m0_to_f32(127) == 1.0f);
    // Values straddling the float range are what a real block scale looks like.
    VJ_CHECK(vegajet::quant::ue8m0_to_f32(127 + 10) == 1024.0f);
    VJ_CHECK(vegajet::quant::ue8m0_to_f32(127 - 10) == 1.0f / 1024.0f);
}

// decode -> encode -> decode must land on the same value for every representable code: that is what "lossless
// round trip" means for a format that is exact on its own codewords.
void test_code_roundtrip() {
    for (int c = 0; c < 16; ++c) {
        const uint8_t code = static_cast<uint8_t>(c);
        const float v = vegajet::quant::fp4_e2m1_to_f32(code);
        bool sat = true;
        const uint8_t back = vegajet::quant::fp4_e2m1_from_f32(v, &sat);
        VJ_CHECK(back == code);
        VJ_CHECK(!sat);
        VJ_CHECK(vegajet::quant::fp4_e2m1_to_f32(back) == v);
    }
    // Between two codes the nearer one wins, and a tie takes the smaller magnitude (deterministic).
    VJ_CHECK(vegajet::quant::fp4_e2m1_from_f32(0.24f) == 0x0);
    VJ_CHECK(vegajet::quant::fp4_e2m1_from_f32(0.26f) == 0x1);
    VJ_CHECK(vegajet::quant::fp4_e2m1_from_f32(0.75f) == 0x1);   // tie 0.5 / 1.0 -> 0.5
    VJ_CHECK(vegajet::quant::fp4_e2m1_from_f32(-0.26f) == 0x9);
    bool sat = false;
    VJ_CHECK(vegajet::quant::fp4_e2m1_from_f32(7.0f, &sat) == 0x7);
    VJ_CHECK(sat);
}

// A block-32 decode against the per-element definition, in both nibble orders.
void test_block_decode_matches_elementwise() {
    const uint32_t n_blocks = 35;  // not a multiple of any tile: the tail must decode too
    std::vector<uint8_t> codes(n_blocks * 16), scales(n_blocks);
    uint32_t st = 12345u;
    const auto next = [&st] {
        st = st * 1664525u + 1013904223u;
        return st >> 24;
    };
    for (auto& c : codes) c = static_cast<uint8_t>(next());
    for (uint32_t b = 0; b < n_blocks; ++b) scales[b] = static_cast<uint8_t>(120 + (b % 12));

    for (NibbleOrder order : {NibbleOrder::LowFirst, NibbleOrder::HighFirst}) {
        std::vector<float> got(n_blocks * 32, 0.0f);
        vegajet::quant::decode_fp4_ue8m0_blocks(codes.data(), scales.data(), n_blocks, got.data(), order);
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const float s = std::ldexp(1.0f, static_cast<int>(scales[b]) - 127);
            for (uint32_t j = 0; j < 16; ++j) {
                const uint8_t byte = codes[b * 16 + j];
                const uint8_t lo = byte & 0x0F, hi = byte >> 4;
                const uint8_t first = order == NibbleOrder::LowFirst ? lo : hi;
                const uint8_t second = order == NibbleOrder::LowFirst ? hi : lo;
                VJ_CHECK(got[b * 32 + 2 * j] == reference_e2m1(first) * s);
                VJ_CHECK(got[b * 32 + 2 * j + 1] == reference_e2m1(second) * s);
            }
        }
        // The encoder is the decoder's inverse: in either nibble order, decoding a byte and re-encoding the
        // values reproduces that byte.
        std::vector<uint8_t> back(n_blocks * 16, 0);
        vegajet::quant::encode_fp4_ue8m0_blocks(got.data(), scales.data(), n_blocks, back.data(), order);
        for (uint32_t b = 0; b < n_blocks; ++b)
            for (uint32_t j = 0; j < 16; ++j) VJ_CHECK(back[b * 16 + j] == codes[b * 16 + j]);
    }
}

}  // namespace

int main() {
    test_decode_tables();
    test_code_roundtrip();
    test_block_decode_matches_elementwise();
    return 0;
}
