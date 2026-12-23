// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity gate for ops/kernels/vj_mla_olora_sliding_delta.hip's vj_ds41_ring_fuse kernel
// (VJ_DS41_RING_FUSE=1): one launch that reads the fp32 KV row, applies the exact vj_ds41_f32_to_bf16
// RNE/NaN-quiet cast, and writes the sliding-window ring (fp8 e4m3 + e8m0 scales, or bf16).
// The oracle is the original two-launch chain: the exact f32->bf16 cast (vj_ds41_hc.hip) followed by the
// real window_ring_write_kernel (same .hip compiled for the host with VJ_CPU_EMU). The fused kernel must
// produce the identical ring bytes (relL2 decoded <= 1e-6; exact bytes make it 0).
#include "tests/ds41_olora_emu_shim.h"
#define VJ_CPU_EMU 1
#include "ops/kernels/vj_mla_olora_sliding_delta.hip"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

// Exact transcription of vj_ds41_f32_to_bf16 (ops/kernels/vj_ds41_hc.hip): RNE, NaN quieted.
uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

double rel_l2(const std::vector<double>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

std::vector<double> decode_ring(const std::vector<uint8_t>& buf, uint32_t slots, uint32_t D, uint32_t fmt) {
    std::vector<double> out;
    if (fmt == vjdelta::kFmtBf16) {
        out.resize(size_t(slots) * D);
        for (uint32_t s = 0; s < slots; ++s) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(buf.data() + size_t(s) * D * 2u);
            for (uint32_t d = 0; d < D; ++d) out[size_t(s) * D + d] = vjdelta::bf2f(p[d]);
        }
        return out;
    }
    const uint32_t nb = D >> 5;
    out.resize(size_t(slots) * D);
    for (uint32_t s = 0; s < slots; ++s) {
        const uint8_t* row = buf.data() + size_t(s) * (D + nb);
        for (uint32_t d = 0; d < D; ++d)
            out[size_t(s) * D + d] = vjdelta::dec_e4m3(row[d]) * vjdelta::dec_e8m0(row[D + (d >> 5)]);
    }
    return out;
}

bool run_case(uint32_t m, uint32_t D, uint32_t start_pos, uint32_t ring_slots, uint32_t fmt, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> src(size_t(m) * D);
    for (auto& v : src) v = nd(rng) * (0.25f + float(rng() % 16));
    // Include bf16 tie / subnormal / large finite patterns: the cast must round exactly like f32_to_bf16.
    if (src.size() >= 8) {
        const float specials[8] = {0.0f, -0.0f, 1.0f + 1.0f / 512.0f, 1.0f + 3.0f / 512.0f,
                                   -1.0e38f, -1.0f - 1.0f / 512.0f, 1.5f / 65536.0f, 1e-6f};
        for (int i = 0; i < 8; ++i) src[i] = specials[i];
    }
    std::vector<uint16_t> bf(size_t(m) * D);
    for (size_t i = 0; i < bf.size(); ++i) bf[i] = f32_to_bf16_host(src[i]);

    const uint32_t row_bytes = fmt == vjdelta::kFmtBf16 ? D * 2u : D + (D >> 5);
    const uint32_t slots = ring_slots ? ring_slots : m;
    const size_t bytes = size_t(slots) * row_bytes;
    std::vector<uint8_t> ref(bytes, 0xA5u), got(bytes, 0xA5u);
    CHECK(vj_window_ring_write_launch(bf.data(), ref.data(), m, D, start_pos, ring_slots, fmt, nullptr) == 0);
    CHECK(vj_ds41_ring_fuse_launch(src.data(), got.data(), m, D, start_pos, ring_slots, fmt, nullptr) == 0);
    const bool exact = std::memcmp(ref.data(), got.data(), bytes) == 0;
    CHECK(exact);

    const auto dr = decode_ring(ref, slots, D, fmt);
    const auto dg = decode_ring(got, slots, D, fmt);
    const double err = rel_l2(dg, dr);
    std::printf("ring_fuse m=%u D=%u pos=%u slots=%u fmt=%u: relL2=%.3e bytes_exact=%d\n",
                m, D, start_pos, ring_slots, fmt, err, int(exact));
    CHECK(err <= 1e-6 && std::isfinite(err));

    // Deliberate-corruption negative control: one flipped code bit must trip the tolerance.
    if (fmt == vjdelta::kFmtFp8E4m3 && dr.size() > 0) {
        std::vector<uint8_t> bad = got;
        size_t idx = 0;
        for (size_t i = 1; i < dr.size(); ++i)
            if (std::fabs(dr[i]) > std::fabs(dr[idx])) idx = i;
        const size_t slot = idx / D, d = idx % D;
        bad[slot * (D + (D >> 5)) + d] ^= 0x80u;  // flip the sign of the largest decoded code
        const auto db = decode_ring(bad, slots, D, fmt);
        const double bad_err = rel_l2(db, dr);
        CHECK(bad_err > 1e-6);
        std::printf("  negative control (+code bit flip): relL2=%.3e (> 1e-6)\n", bad_err);
    }
    return exact && err <= 1e-6;
}

}  // namespace

int main() {
    run_case(1, 512, 0, 128, vjdelta::kFmtFp8E4m3, 1);     // DS41 ring, first slot
    run_case(1, 512, 127, 128, vjdelta::kFmtFp8E4m3, 2);   // last slot
    run_case(1, 512, 128, 128, vjdelta::kFmtFp8E4m3, 3);   // wrap to slot 0
    run_case(1, 512, 1000, 128, vjdelta::kFmtFp8E4m3, 4);  // modulo wrap
    run_case(2, 512, 127, 128, vjdelta::kFmtFp8E4m3, 5);   // m > 1 slots 127,0
    run_case(5, 512, 200, 128, vjdelta::kFmtFp8E4m3, 6);   // m > 1 ring wrap
    run_case(130, 64, 0, 128, vjdelta::kFmtFp8E4m3, 7);    // m > ring_slots: overwritten prefix is skipped
    run_case(2, 128, 0, 0, vjdelta::kFmtFp8E4m3, 8);       // chunk buffer (no ring)
    run_case(1, 512, 33, 128, vjdelta::kFmtBf16, 9);       // bf16 ring format
    run_case(3, 256, 0, 0, vjdelta::kFmtBf16, 10);         // bf16 chunk buffer
    std::printf(fails ? "test_ds41_ring_fuse_cpu: %d FAILED\n" : "test_ds41_ring_fuse_cpu: PASS\n", fails);
    return fails ? 1 : 0;
}
