// SPDX-License-Identifier: AGPL-3.0-only
// W71 offline CPU test: the batched-verify BF16 zero-host seed (vj_ds41_verify_seed_bf16, ZeroSeed::Bf16 in
// VmEngine::prefill_chunk) must reproduce the legacy host path bit-for-bit:
//   host: dec_bf16 (DecoderRegistry::decode_row_f32) -> F32 rows -> x / hc (all streams) / res = 0 / premix;
//   device: u32(bf16) << 16 for x and every hc stream, res = 0, premix_word(c) for c < 4.
// Exhaustive over all 65,536 BF16 encodings (including +-0, subnormals, +-inf and every NaN payload), plus an
// M x cols x streams layout check of the kernel's index math on a CPU emulation.
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_ds41_verify_seed.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
// CPU emulation of vj_ds41_verify_seed_bf16 (ops/kernels/vj_ds41_verify_seed.hip), one (m, c) per "thread".
void seed_bf16(const uint16_t* raw, uint32_t* x, uint32_t* res, uint32_t* hc, uint32_t* premix,
               uint32_t M, uint32_t cols, uint32_t streams) {
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t i = m * cols + c;
            const uint32_t b = static_cast<uint32_t>(raw[i]) << 16;
            if (x) x[i] = b;
            if (res) res[i] = 0;
            if (hc) for (uint32_t h = 0; h < streams; ++h) hc[(m * streams + h) * cols + c] = b;
            if (premix && c < 4) premix[m * 4 + c] = vjds41seed::premix_word(c);
        }
}
}  // namespace

int main() {
    // 1. Exhaustive scalar identity against the host decoder.
    size_t nan_payloads = 0;
    for (uint32_t v = 0; v < 65536u; ++v) {
        const uint16_t h = static_cast<uint16_t>(v);
        const float host = vegajet::quant::bf16_to_f32(h);
        assert(bits(host) == (v << 16) && "dec_bf16 must be a pure 16-bit widening for the device seed to be exact");
        nan_payloads += ((v & 0x7f80u) == 0x7f80u) && (v & 0x7fu);
    }
    // 2. Layout: M=12 (max verify width), cols=5120 (DS41 d_model), streams=4 (hc), compared with the legacy host
    //    image (decode -> x row, replicated hc rows, zero res, premix {1,0,0,0}).
    const uint32_t M = 12, cols = 5120, S = 4;
    std::vector<uint16_t> raw(size_t(M) * cols);
    uint32_t lcg = 0x9e3779b9u;
    for (auto& r : raw) { lcg = lcg * 1664525u + 1013904223u; r = static_cast<uint16_t>(lcg >> 16); }
    std::vector<uint32_t> x(raw.size()), res(raw.size(), 0xdeadbeefu), hc(raw.size() * S), pm(M * 4, 0xdeadbeefu);
    seed_bf16(raw.data(), x.data(), res.data(), hc.data(), pm.data(), M, cols, S);
    std::vector<float> row(cols);
    for (uint32_t m = 0; m < M; ++m) {
        const bool ok = vegajet::quant::DecoderRegistry::instance().decode_row_f32(
            vegajet::quant::DiskQuantType::BF16, reinterpret_cast<const uint8_t*>(raw.data() + size_t(m) * cols),
            row.data(), cols);
        assert(ok);
        for (uint32_t c = 0; c < cols; ++c) {
            assert(x[size_t(m) * cols + c] == bits(row[c]));
            assert(res[size_t(m) * cols + c] == 0u);
            for (uint32_t h = 0; h < S; ++h) assert(hc[(size_t(m) * S + h) * cols + c] == bits(row[c]));
        }
        assert(pm[m * 4] == 0x3f800000u && pm[m * 4 + 1] == 0u && pm[m * 4 + 2] == 0u && pm[m * 4 + 3] == 0u);
    }
    // 3. Byte budget: the BF16 raw image is half of the F32 x image the host used to upload.
    static_assert(vjds41seed::bf16_row_bytes(5120) * 2 == 5120 * 4);
    std::printf("test_w71_verify_seed_bf16_cpu: PASS (65536/65536 encodings incl. %zu NaN payloads bit-exact; "
                "M=12 x 5120 x 4 streams layout exact; upload %u -> %u B per M=4 step)\n",
                nan_payloads, 4u * 5120u * 4u, 4u * 5120u * 2u);
    return 0;
}
