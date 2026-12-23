// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity gate for vj_ds41_router_logits (VJ_DS41_ZERO_VM_BLOCKS=1): replaces the last bytecode GemvF32 op
// left in vj_vm_ffn_block with a standalone <=40 VGPR dispatch. Replays the exact 64-lane wave order of the
// lossless BF16 image and of both FP32 orders (fast float4/float2 and serial FMA chain), comparing each against
// an independent fp64 reference over decoded weights.
#include "ops/kernels/vj_ds41_router_gemv.hip"
#include "tests/test_common.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace vegajet::ds41rg;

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
};

double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / (den > 0.0 ? den : 1.0));
}

void run_case(uint32_t rows, bool bf16, bool fast) {
    constexpr uint32_t kDim = 5120u;
    Rng rx(0x7171u + rows * 19u + (bf16 ? 1u : 0u));
    Rng rw(0x4242u + rows * 11u + (bf16 ? 3u : fast ? 5u : 7u));
    std::vector<float> x(kDim);
    for (uint32_t i = 0; i < kDim; ++i) x[i] = rx.uniform(-2.0f, 2.0f);
    std::vector<float> wdec(static_cast<size_t>(rows) * kDim);
    std::vector<uint8_t> wimg(static_cast<size_t>(rows) * kDim * (bf16 ? 2u : 4u));
    uint16_t* w16 = reinterpret_cast<uint16_t*>(wimg.data());
    float* w32 = reinterpret_cast<float*>(wimg.data());
    for (size_t i = 0; i < wdec.size(); ++i) {
        const float v = rw.uniform(-1.0f, 1.0f);
        if (bf16) {
            uint32_t u;
            std::memcpy(&u, &v, 4);
            const uint16_t h = static_cast<uint16_t>(u >> 16);
            w16[i] = h;
            wdec[i] = rg_bf16_to_f32(h);
        } else {
            w32[i] = v;
            wdec[i] = v;
        }
    }
    std::vector<float> y(rows, 0.0f);
    vjds41spec::RouterLogitsArgs a{};
    a.x = reinterpret_cast<uint64_t>(x.data());
    a.w = reinterpret_cast<uint64_t>(wimg.data());
    a.y = reinterpret_cast<uint64_t>(y.data());
    a.status = 0x1234u;
    a.dim = kDim;
    a.rows = rows;
    a.w_fmt = bf16 ? 1u : 0u;
    a.flags = fast ? 1u : 0u;
    VJ_CHECK(vj_ds41_router_logits_cpu_run(a, 240u, y.data()) == 1);

    std::vector<double> ref(rows, 0.0);
    for (uint32_t r = 0; r < rows; ++r) {
        double s = 0.0;
        const size_t base = static_cast<size_t>(r) * kDim;
        for (uint32_t c = 0; c < kDim; ++c) s += static_cast<double>(wdec[base + c]) * static_cast<double>(x[c]);
        ref[r] = s;
    }
    const double l2 = rel_l2(y, ref);
    std::printf("router_logits rows=%u %s%s: relL2=%.3e\n", rows, bf16 ? "bf16" : "f32",
                (!bf16 && fast) ? " fast" : (!bf16 ? " serial" : ""), l2);
    VJ_CHECK(l2 < 1e-5);
}

}  // namespace

int main() {
    for (uint32_t rows : {24u, 136u, 384u}) {
        run_case(rows, true, false);
        run_case(rows, false, true);
        run_case(rows, false, false);
    }
    // Invalid geometry must fail closed without touching the output.
    vjds41spec::RouterLogitsArgs bad{};
    bad.dim = 36u; bad.rows = 1u; bad.w_fmt = 0u;
    bad.x = 16u; bad.w = 32u; bad.y = 48u; bad.status = 64u;
    float dummy = -7.0f;
    VJ_CHECK(vj_ds41_router_logits_cpu_run(bad, 240u, &dummy) == 0);
    VJ_CHECK(dummy == -7.0f);
    std::puts("test_ds41_zero_vm_cpu: PASS");
    return 0;
}
