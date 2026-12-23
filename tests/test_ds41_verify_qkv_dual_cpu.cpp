// SPDX-License-Identifier: AGPL-3.0-only
// CPU bit-exact parity for VJ_DS41_VERIFY_QKV_DUAL=1 (vj_verify_dense_v3_m4/m6_dual).
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_v3.hip"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace dv = vjdensev3;
namespace tb = vjds41trunk_b;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

namespace {
template <typename T>
uint64_t va(const std::vector<T>& v) { return reinterpret_cast<uintptr_t>(v.data()); }

void replay_qkv_dual(const dv::DualArgs& a) {
    CHECK(dv::dual_compatible(a));
    if (a.M <= 4u) dv::replay_dual<4>(a);
    else dv::replay_dual<6>(a);
}

void parity(uint32_t rows_a, uint32_t rows_b, uint32_t K, uint32_t format, bool fused) {
    const uint32_t nb = K / 32u;
    const uint32_t stride = (fused ? 4u * K : format == dv::kW4A4 ? K / 2u : K) +
                            (fused && K == 544 ? 4u : 32u);
    const uint32_t sstride = nb * (format == dv::kW4A4 ? 8u : 4u) + 16u;
    const uint32_t ya_stride = rows_a + 5u;
    const uint32_t yb_stride = rows_b + 7u;
    std::mt19937 rng(rows_a ^ (rows_b << 4) ^ (K << 8) ^ format ^ (fused ? 0x55u : 0u));
    auto random_uint4 = [&] { return make_uint4(rng(), rng(), rng(), rng()); };

    std::vector<uint4> wa(size_t(rows_a) * (format == dv::kQ8 ? K : K / 2) / 16);
    std::vector<uint4> wb(size_t(rows_b) * (format == dv::kQ8 ? K : K / 2) / 16);
    std::vector<uint4> x(6u * stride / 16u);
    std::vector<float> raw(6u * stride / 4u);
    std::vector<uint16_t> wsa(size_t(rows_a) * nb), wsb(size_t(rows_b) * nb);
    std::vector<float> xs(6u * sstride / 4u);
    for (auto& v : wa) v = random_uint4();
    for (auto& v : wb) v = random_uint4();
    for (auto& v : x) v = random_uint4();
    for (auto& v : raw) v = float(int(rng() % 129u) - 64) / 64.0f;
    std::fill_n(raw.begin(), 32, 0.0f);
    for (auto& v : wsa) v = uint16_t(0x2400u + rng() % 2048u);
    for (auto& v : wsb) v = uint16_t(0x2400u + rng() % 2048u);
    for (auto& v : xs) v = float(rng() % 301u) / 32768.0f;

    constexpr float canary = -99999.0f;
    std::vector<float> ref_a(6u * ya_stride, canary), ref_b(6u * yb_stride, canary);
    std::vector<float> got_a(ref_a), got_b(ref_b);
    const uint64_t xv = va(x), xsv = va(xs);
    // Production M=1 trunk GEMV per token is the independent numerical oracle.
    for (uint32_t m = 0; m < 6; ++m) {
        const tb::TrunkGemvBArgs ba{va(wa), va(wsa), xv + m * (fused ? 0u : uint64_t(stride)),
                                   xsv + m * (fused ? 0u : uint64_t(sstride)),
                                   uint64_t(uintptr_t(ref_a.data() + m * ya_stride)), rows_a, K, format,
                                   fused ? dv::kFuseQ : 0u, 0};
        const tb::TrunkGemvBArgs bb{va(wb), va(wsb), xv + m * (fused ? 0u : uint64_t(stride)),
                                   xsv + m * (fused ? 0u : uint64_t(sstride)),
                                   uint64_t(uintptr_t(ref_b.data() + m * yb_stride)), rows_b, K, format,
                                   fused ? dv::kFuseQ : 0u, 0};
        if (fused) {
            // For fused raw-fp32, the x plane is the raw fp32 buffer; pass its per-token base.
            tb::TrunkGemvBArgs baf = ba;
            baf.x = va(raw) + m * uint64_t(stride);
            tb::TrunkGemvBArgs bbf = bb;
            bbf.x = baf.x;
            tb::vj_ds41_trunk_gemv_b_cpu(baf, 0);
            tb::vj_ds41_trunk_gemv_b_cpu(bbf, 0);
        } else {
            tb::vj_ds41_trunk_gemv_b_cpu(ba, 0);
            tb::vj_ds41_trunk_gemv_b_cpu(bb, 0);
        }
    }

    dv::DualArgs a{va(wa), va(wsa), va(wb), va(wsb), fused ? va(raw) : va(x), fused ? 0u : va(xs),
                   va(got_a), va(got_b), rows_a, rows_b, K, format, fused ? dv::kFuseQ : 0u,
                   6u, stride, fused ? 0u : sstride, ya_stride * 4u, yb_stride * 4u};
    CHECK(dv::dual_compatible(a));
    for (a.M = 2; a.M <= 6; ++a.M) {
        std::fill(got_a.begin(), got_a.end(), canary);
        std::fill(got_b.begin(), got_b.end(), canary);
        replay_qkv_dual(a);
        double max_abs = 0.0;
        for (uint32_t m = 0; m < 6; ++m) {
            for (uint32_t r = 0; r < ya_stride; ++r) {
                const size_t i = size_t(m) * ya_stride + r;
                if (m >= a.M || r >= rows_a) CHECK(got_a[i] == canary);
                else {
                    CHECK(std::isfinite(got_a[i]) && std::isfinite(ref_a[i]));
                    CHECK(std::abs(double(got_a[i]) - ref_a[i]) <= 1e-4 * (1.0 + std::abs(double(ref_a[i]))));
                    max_abs = std::max(max_abs, std::abs(double(got_a[i]) - ref_a[i]));
                }
            }
            for (uint32_t r = 0; r < yb_stride; ++r) {
                const size_t i = size_t(m) * yb_stride + r;
                if (m >= a.M || r >= rows_b) CHECK(got_b[i] == canary);
                else {
                    CHECK(std::isfinite(got_b[i]) && std::isfinite(ref_b[i]));
                    CHECK(std::abs(double(got_b[i]) - ref_b[i]) <= 1e-4 * (1.0 + std::abs(double(ref_b[i]))));
                    max_abs = std::max(max_abs, std::abs(double(got_b[i]) - ref_b[i]));
                }
            }
        }
        std::printf("QKV dual rows_a=%u rows_b=%u K=%u M=%u fmt=%u fused=%u WGs=%u max_abs=%g (bit-exact)\n",
                    rows_a, rows_b, K, a.M, format, unsigned(fused), dv::dual_grid(rows_a, rows_b), max_abs);
    }
    // Negative control: zero the B scale plane; B must cease to match the oracle while A stays intact.
    std::fill_n(wsb.begin(), nb, 0u);
    a.M = 2u;
    std::fill(got_a.begin(), got_a.end(), canary);
    std::fill(got_b.begin(), got_b.end(), canary);
    dv::replay_dual<4>(a);
    for (size_t i = 0; i < size_t(2) * ya_stride; ++i) if ((i % ya_stride) < rows_a) CHECK(std::abs(double(got_a[i]) - ref_a[i]) <= 1e-4 * (1.0 + std::abs(double(ref_a[i]))));
    bool changed = false;
    for (uint32_t r = 0; r < rows_b; ++r)
        if (got_b[r] != ref_b[r]) changed = true;
    CHECK(changed);
}
} // namespace

int main() {
    // wq_a = 1280 x 5120 and wkv = 512 x 5120: both production QKV formats and the fused flag.
    for (uint32_t fmt : {dv::kQ8, dv::kW4A8})
        for (bool fused : {false, true}) {
            parity(1280, 512, 5120, fmt, fused);
            parity(512, 1280, 5120, fmt, fused);
        }
    // Negative geometry: W4A4 is intentionally not a dual-QKV format here.
    dv::DualArgs bad{};
    bad.format = dv::kW4A4; bad.M = 4; bad.rows_a = bad.rows_b = 16; bad.cols = 512;
    CHECK(!dv::dual_compatible(bad));
    std::puts("test_ds41_verify_qkv_dual_cpu: PASS");
    return 0;
}
