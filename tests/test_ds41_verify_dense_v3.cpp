// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_v3.hip"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace dv = vjdensev3;
namespace tb = vjds41trunk_b;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

namespace {
template <uint32_t MaxM>
void replay(const dv::Args& a) {
    CHECK(dv::compatible(a));
    switch (a.format) {
        case dv::kW4A4: dv::replay<MaxM, dv::kW4A4>(a); break;
        case dv::kW4A8: dv::replay<MaxM, dv::kW4A8>(a); break;
        default: dv::replay<MaxM, dv::kQ8>(a); break;
    }
}

template <typename T>
uint64_t va(const std::vector<T>& v) { return reinterpret_cast<uintptr_t>(v.data()); }

void parity(uint32_t N, uint32_t K, uint32_t format, bool fused) {
    const uint32_t nb = K / 32u;
    const uint32_t stride = (fused ? 4u * K : format == dv::kW4A4 ? K / 2u : K) +
                            (fused && K == 544 ? 4u : 32u); // also exercise fused dword-only alignment
    const uint32_t sstride = nb * (format == dv::kW4A4 ? 8u : 4u) + 16u;
    const uint32_t ystride = N + 5u;
    std::mt19937 rng(N ^ (K << 8) ^ format);
    // Native row-major planes: packed 2's complement nibbles (W4), signed
    // bytes (Q8), finite half scales. Exercise the entire signed code range.
    std::vector<uint4> w(size_t(N) * (format == dv::kQ8 ? K : K / 2) / 16);
    std::vector<uint4> x(6u * stride / 16u);
    std::vector<float> raw(6u * stride / 4u);
    std::vector<uint16_t> ws(size_t(N) * nb);
    std::vector<float> xs(6u * sstride / 4u);
    auto random_uint4 = [&] {
        const uint32_t a = rng(), b = rng(), c = rng(), d = rng();
        return make_uint4(a, b, c, d);
    };
    for (auto& v : w) v = random_uint4();
    for (auto& v : x) v = random_uint4();
    for (auto& v : raw) v = float(int(rng() % 129u) - 64) / 64.0f;
    std::fill_n(raw.begin(), 32, 0.0f); // zero fused quant block
    for (auto& v : ws) v = uint16_t(0x2400u + rng() % 2048u);
    for (auto& v : xs) v = float(rng() % 301u) / 32768.0f;

    constexpr float canary = -99999.0f;
    std::vector<float> ref(6u * ystride, canary), got(ref);
    dv::Args a{va(w), va(ws), fused ? va(raw) : va(x), fused ? 0u : va(xs), va(got),
               N, K, format, fused ? dv::kFuseQ : 0u, 6u, stride, fused ? 0u : sstride, ystride * 4u};
    for (uint32_t m = 0; m < 6; ++m) {
        const tb::TrunkGemvBArgs b{a.w, a.ws, a.x + m * a.x_tok_bytes, a.xs + m * a.xs_tok_bytes,
                                  va(ref) + m * a.y_tok_bytes, N, K, format, a.flags, 0};
        tb::vj_ds41_trunk_gemv_b_cpu(b, 0);
    }
    for (a.M = 2; a.M <= 6; ++a.M) {
        std::fill(got.begin(), got.end(), canary);
        if (a.M <= 4) replay<4>(a); else replay<6>(a);
        double max_abs = 0.0;
        for (uint32_t m = 0; m < 6; ++m) {
            for (uint32_t r = 0; r < ystride; ++r) {
                const size_t i = size_t(m) * ystride + r;
                if (m >= a.M || r >= N) CHECK(got[i] == canary);
                else {
                    CHECK(std::isfinite(got[i]) && std::isfinite(ref[i]));
                    max_abs = std::max(max_abs, std::abs(double(got[i]) - ref[i]));
                }
            }
        }
        std::printf("N=%u K=%u M=%u fmt=%u fused=%u WGs=%u max_abs=%g\n",
                    N, K, a.M, format, fused, dv::grid(N), max_abs);
        CHECK(max_abs <= 1e-4);
    }
    // Negative control: verify the replay consumes this weight plane.
    std::fill_n(ws.begin(), nb, 0u);
    a.M = 2;
    replay<4>(a);
    CHECK(got[0] == 0.0f && std::abs(got[0] - ref[0]) > 1e-4f);
}
} // namespace

int main() {
    // Compare the new sign extension to the old multiply, including every
    // low/high nibble combination in each byte position of a mixed word.
    for (uint32_t lane = 0; lane < 32; lane += 8) {
        for (uint32_t byte = 0; byte < 256; ++byte) {
            const uint32_t w = (0x780f9ba3u & ~(255u << lane)) | (byte << lane);
            const uint32_t even = w & 0x0f0f0f0fu, odd = (w >> 4) & 0x0f0f0f0fu;
            CHECK(dv::unpack4<0>(w) == (even | ((even & 0x08080808u) * 31u)));
            CHECK(dv::unpack4<4>(w) == (odd | ((odd & 0x08080808u) * 31u)));
        }
    }
    std::puts("W4A8 unpack: bit-exact for all 256 byte codes at each byte position");
    constexpr uint32_t shapes[][2] = {{5120, 1024}, {1707, 1024}, {1280, 5120}, {1536, 5120},
                                      {512, 5120}, {9, 3104}, {9, 544}, {9, 864}}; // ragged first/second bursts
    for (const auto& nk : shapes)
        for (uint32_t fmt : {dv::kW4A4, dv::kW4A8, dv::kQ8})
            for (bool fused : {false, true}) parity(nk[0], nk[1], fmt, fused);
    return 0;
}
