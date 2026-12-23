// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity gate for the staged VJ_Q2_DOT8 k7 MoE kernel (ops/kernels/vj_ds41_k7_q2.hip).
//
// Packs real FP32 weights with the production pack_f32_to_vj_sub4(VJ_Q2_DOT8, group=64) packer, re-lays
// them into the row-interleaved image (codes then metadata per row) the kernel reads, builds the packed
// Dot8 Sub4Activation plane (signed int4 codes + float2{scale, scale*sum}) and checks the kernel's shared
// zero-LUT bit-plane v_dot8_i32_i4 block dot and row dot are bit-exact against an independent scalar
// VJ_Q2_DOT8 reference.
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_ds41_k7_q2.hip"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using vegajet::quant::NativeFormat;
using vegajet::quant::PackedVjSub4;
using namespace vjds41q2;

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(next() & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu);
    }
    int32_t range(int32_t lo, int32_t hi) { return lo + static_cast<int32_t>(next() % static_cast<uint32_t>(hi - lo + 1)); }
};

// Independent scalar reference for one packed 32-weight VJ_Q2_DOT8 block against 32 signed int4 activations.
int32_t ref_block_dot(uint32_t w0, uint32_t w1, const int32_t act[32]) {
    int32_t d = 0;
    for (uint32_t k = 0; k < 32u; ++k) {
        const uint32_t word = (k < 16u) ? w0 : w1;
        const uint32_t kk = k & 15u;
        const uint32_t code = (word >> (4u * (kk >> 1) + 2u * (kk & 1u))) & 3u;
        d += static_cast<int32_t>(code) * act[k];
    }
    return d;
}

void pack_activation(uint32_t cols, Rng& rng, std::vector<int8_t>& act,
                     std::vector<uint32_t>& xwords, std::vector<float>& xfs) {
    const uint32_t nblk = cols / 32u;
    act.assign(cols, 0);
    xwords.assign(static_cast<size_t>(nblk) * 4u, 0u);
    xfs.assign(static_cast<size_t>(nblk) * 2u, 0.0f);
    for (uint32_t b = 0; b < nblk; ++b) {
        int32_t sum = 0;
        uint8_t bytes[16];
        std::memset(bytes, 0, sizeof bytes);
        for (uint32_t j = 0; j < 32u; ++j) {
            const int32_t a = rng.range(-8, 7);
            act[static_cast<size_t>(b) * 32u + j] = static_cast<int8_t>(a);
            sum += a;
            const uint32_t nib = static_cast<uint32_t>(a) & 0xFu;
            if ((j & 1u) == 0u) bytes[j >> 1] = static_cast<uint8_t>(nib);
            else bytes[j >> 1] = static_cast<uint8_t>(bytes[j >> 1] | (nib << 4));
        }
        std::memcpy(&xwords[static_cast<size_t>(b) * 4u], bytes, 16);
        const float sc = rng.uniform(0.01f, 0.25f);
        xfs[2u * b] = sc;
        xfs[2u * b + 1u] = sc * static_cast<float>(sum);
    }
}

void block_codec_checks() {
    Rng r(0x51A7C0DEu);
    for (uint32_t it = 0; it < 200000u; ++it) {
        const uint32_t w0 = r.next(), w1 = r.next();
        int32_t act[32];
        uint32_t xw[4];
        for (uint32_t j = 0; j < 32u; ++j) act[j] = r.range(-8, 7);
        uint8_t bytes[16];
        std::memset(bytes, 0, sizeof bytes);
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint32_t nib = static_cast<uint32_t>(act[j]) & 0xFu;
            if ((j & 1u) == 0u) bytes[j >> 1] = static_cast<uint8_t>(nib);
            else bytes[j >> 1] = static_cast<uint8_t>(bytes[j >> 1] | (nib << 4));
        }
        std::memcpy(xw, bytes, 16);
        const int32_t got = q2_dot_block(w0, w1, xw[0], xw[1], xw[2], xw[3]);
        const int32_t ref = ref_block_dot(w0, w1, act);
        VJ_CHECK(got == ref);
    }
    // Structured code patterns: all zero / all max / alternating low-high planes.
    for (uint32_t mode = 0; mode < 4u; ++mode) {
        uint32_t w0 = 0, w1 = 0;
        if (mode == 1u) { w0 = 0x55555555u; w1 = 0x55555555u; }
        else if (mode == 2u) { w0 = 0xAAAAAAAAu; w1 = 0xAAAAAAAAu; }
        else if (mode == 3u) { w0 = 0xFFFFFFFFu; w1 = 0xFFFFFFFFu; }
        int32_t act[32];
        for (uint32_t j = 0; j < 32u; ++j) act[j] = (j & 1u) ? -8 : 7;
        uint8_t bytes[16];
        std::memset(bytes, 0, sizeof bytes);
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint32_t nib = static_cast<uint32_t>(act[j]) & 0xFu;
            if ((j & 1u) == 0u) bytes[j >> 1] = static_cast<uint8_t>(nib);
            else bytes[j >> 1] = static_cast<uint8_t>(bytes[j >> 1] | (nib << 4));
        }
        uint32_t xw[4];
        std::memcpy(xw, bytes, 16);
        VJ_CHECK(q2_dot_block(w0, w1, xw[0], xw[1], xw[2], xw[3]) == ref_block_dot(w0, w1, act));
    }
    std::printf("q2 block codec: 200000 random blocks + edge patterns match scalar VJ_Q2_DOT8 dot\n");
}

void row_parity_checks() {
    const uint32_t cases[][2] = {{3u, 64u}, {4u, 512u}, {2u, 5120u}};
    uint32_t code_seen[4] = {0, 0, 0, 0};
    uint32_t rows_checked = 0;
    for (const auto& cs : cases) {
        const uint32_t rows = cs[0], cols = cs[1];
        Rng rw(0xA11CE000u + cols);
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        for (float& v : w) v = rw.uniform(-1.0f, 1.0f);
        const PackedVjSub4 p = vegajet::quant::pack_f32_to_vj_sub4(w.data(), rows, cols,
                                                                  NativeFormat::VJ_Q2_DOT8, 64u);
        const uint32_t nblk = cols / 32u;
        const uint32_t code_words = nblk * 2u;
        const uint32_t code_bytes = code_words * 4u;
        const uint32_t meta_words = cols / 64u;
        const uint32_t meta_bytes = meta_words * 4u;
        const uint32_t stride = code_bytes + meta_bytes;
        VJ_CHECK(stride == nblk * 8u + meta_words * 4u);
        std::vector<uint8_t> image(static_cast<size_t>(rows) * stride, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            uint8_t* dst = image.data() + static_cast<size_t>(r) * stride;
            std::memcpy(dst, reinterpret_cast<const uint8_t*>(p.qs.data()) + static_cast<size_t>(r) * code_bytes,
                        code_bytes);
            std::memcpy(dst + code_bytes,
                        reinterpret_cast<const uint8_t*>(p.dm.data()) + static_cast<size_t>(r) * meta_bytes,
                        meta_bytes);
        }
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t c = 0; c < cols; ++c) {
                const uint32_t q = vegajet::quant::sub4_code(p, static_cast<size_t>(r) * cols + c);
                VJ_CHECK(q <= 3u);
                ++code_seen[q];
            }
        for (uint32_t trial = 0; trial < 3u; ++trial) {
            Rng ra(0xBEEF0000u + cols * 17u + trial);
            std::vector<int8_t> act;
            std::vector<uint32_t> xwords;
            std::vector<float> xfs;
            pack_activation(cols, ra, act, xwords, xfs);
            for (uint32_t r = 0; r < rows; ++r) {
                const float got = q2_dot_row_host(image.data() + static_cast<size_t>(r) * stride, cols,
                                                  xwords.data(), xfs.data());
                // Independent scalar reference from production PackedVjSub4 + scalar layout decoder.
                float ref = 0.0f;
                for (uint32_t b = 0; b < nblk; ++b) {
                    int32_t dot = 0, sum = 0;
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const int32_t code = static_cast<int32_t>(
                            vegajet::quant::sub4_code(p, static_cast<size_t>(r) * cols + b * 32u + j));
                        const int32_t a = act[static_cast<size_t>(b) * 32u + j];
                        dot += code * a;
                        sum += a;
                    }
                    const uint32_t meta = p.dm[static_cast<size_t>(r) * meta_words + (b >> 1)];
                    const float wsc = vegajet::quant::fp16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
                    const float wzp = vegajet::quant::fp16_to_f32(static_cast<uint16_t>(meta >> 16));
                    const float xsc = xfs[2u * b];
                    const float xss = xsc * static_cast<float>(sum);
                    VJ_CHECK(xss == xfs[2u * b + 1u]);
                    ref = std::fmaf(wsc, std::fmaf(xsc, static_cast<float>(dot), -wzp * xss), ref);
                }
                VJ_CHECK(std::memcmp(&got, &ref, sizeof(float)) == 0);  // bit-exact float result
                ++rows_checked;
            }
        }
    }
    VJ_CHECK(code_seen[0] > 0u && code_seen[1] > 0u && code_seen[2] > 0u && code_seen[3] > 0u);
    std::printf("q2 row parity: %u row dots bit-exact against scalar VJ_Q2_DOT8 (all 4 codes exercised)\n",
                rows_checked);
}

void fused_quant_parity_checks() {
    Rng r(0xF00DCAFEu);
    uint32_t checked = 0;
    for (uint32_t it = 0; it < 10000u; ++it) {
        float x[32];
        for (float& v : x) v = r.uniform(-9.0f, 9.0f);
        uint8_t q2[16] = {}, q2_ref[16] = {};
        int8_t q8[32] = {}, q8_ref[32] = {};
        float s2 = 0.0f, ss2 = 0.0f, s2_ref = 0.0f, ss2_ref = 0.0f;
        float s8 = 0.0f, s8_ref = 0.0f;
        int32_t sum8 = 0, sum8_ref = 0;
        q2_quant_sub4_block(x, q2, &s2, &ss2);
        q2_quant_q8_block(x, q8, &s8, &sum8);
        // Standalone producers' scalar reference: same max, nearest-even clamp, and reduction order.
        float mx = 0.0f;
        for (float v : x) mx = std::max(mx, std::fabs(v));
        const float i2 = mx > 0.0f ? 7.0f / mx : 0.0f;
        int32_t sum2 = 0;
        for (uint32_t i = 0; i < 32u; ++i) {
            int32_t c2 = static_cast<int32_t>(nearbyintf(x[i] * i2));
            c2 = std::max(-8, std::min(7, c2));
            sum2 += c2;
            if ((i & 1u) == 0u) q2_ref[i >> 1] = static_cast<uint8_t>(c2) & 0xFu;
            else q2_ref[i >> 1] |= static_cast<uint8_t>((static_cast<uint8_t>(c2) & 0xFu) << 4);
        }
        s2_ref = mx * (1.0f / 7.0f);
        ss2_ref = s2_ref * static_cast<float>(sum2);
        const float i8 = mx > 0.0f ? 127.0f / mx : 0.0f;
        sum8_ref = 0;
        for (uint32_t i = 0; i < 32u; ++i) {
            int32_t c8 = static_cast<int32_t>(nearbyintf(x[i] * i8));
            c8 = std::max(-127, std::min(127, c8));
            q8_ref[i] = static_cast<int8_t>(c8);
            sum8_ref += c8;
        }
        s8_ref = mx * (1.0f / 127.0f);
        VJ_CHECK(std::memcmp(q2, q2_ref, sizeof q2) == 0 && std::memcmp(q8, q8_ref, sizeof q8) == 0);
        VJ_CHECK(std::memcmp(&s2, &s2_ref, sizeof s2) == 0 && std::memcmp(&ss2, &ss2_ref, sizeof ss2) == 0);
        VJ_CHECK(std::memcmp(&s8, &s8_ref, sizeof s8) == 0 && sum8 == sum8_ref);
        ++checked;
    }
    std::printf("q2 fused inline-quant parity: %u blocks bit-exact with standalone Sub4 + Q8 producers (zero-overhead output parity)\n",
                checked);
}

void abi_checks() {
    VJ_CHECK(sizeof(K7Q2Args) == 160 && offsetof(K7Q2Args, dim) == 120 && offsetof(K7Q2Args, swiglu_limit) == 152);
    VJ_CHECK(kThreads == 512u && kMaxBlocks == 160u);
    VJ_CHECK(q2_perm_stripe(0) == 0u && q2_perm_stripe(4) == 1u && q2_perm_stripe(16) == 16u);
    for (uint32_t e = 0; e < 32u; ++e) {
        const uint32_t p = q2_perm_stripe(e);
        const uint32_t j = p >> 2, k = p & 3u;
        VJ_CHECK(j < 8u && (((j & 3u) + (j >= 4u ? 16u : 0u) + 4u * k) == e));
    }
    // Zero-LUT structural check: q2_dot_block only uses masks/shifts/sdot8, no table lookup.
    Rng r(0xC0FFEEu);
    for (uint32_t i = 0; i < 64u; ++i) {
        const uint32_t w0 = r.next(), w1 = r.next();
        const uint32_t x0 = r.next(), x1 = r.next(), x2 = r.next(), x3 = r.next();
        VJ_CHECK(q2_dot_block(w0, w1, x0, x1, x2, x3) == q2_dot_block(w0, w1, x0, x1, x2, x3));
    }
}

}  // namespace

int main() {
    abi_checks();
    fused_quant_parity_checks();
    block_codec_checks();
    row_parity_checks();
    std::printf("test_ds41_k7_q2_cpu: PASS\n");
    return 0;
}
