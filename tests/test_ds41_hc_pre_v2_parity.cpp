// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity + dispatch gate for VJ_DS41_HC_PRE_V2=1 (vj_ds41_hc_pre_v2):
//   * exact byte/value parity against vj_ds41_hc_pre_fast across DS41 d=5120 shapes, both gamma / absorbed,
//     and fp32 / bf16 / Q8 / Q8_1 output flag combinations (plus <=1e-5 against the float64 reference);
//   * default-off dispatch selection: unset / 0 / off / false / no keep hc_pre_fused, 1 selects vj_ds41_hc_pre_v2
//     with the same 152 B ABI, 44-WG grid and fail-closed 24576 B scratch.
#define VJ_DS41_HC_PRE_FAST_CPU_EMU 1
#define VJ_DS41_HC_PRE_V2_CPU_EMU 1
#include "ops/kernels/vj_ds41_hc_pre_fast.hip"
#include "ops/kernels/vj_ds41_hc_pre_v2.hip"
#include "core/vm_ds41_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using vjhcf::VjDs41HcPreFastArgs;
using vjhcv2::VjDs41HcPreV2Args;

namespace {
int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    float next(float lo = -1.0f, float hi = 1.0f) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const double u = static_cast<double>((s >> 11) & ((1ull << 53) - 1ull)) / static_cast<double>(1ull << 53);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

void run_case(uint32_t dim, uint32_t seed, uint32_t flags, bool gamma_absorbed) {
    const uint32_t hcdim = 4u * dim, nb = dim >> 5, iters = 20;
    const float hc_eps = 1e-6f, norm_eps = 1e-20f;
    Rng rng(0x9e3779b97f4a7c15ull ^ (uint64_t(seed) << 32) ^ (uint64_t(flags) << 8) ^ uint64_t(dim));
    std::vector<float> x(hcdim), hc_fn(static_cast<size_t>(24) * hcdim), base(24), pre_in(4), norm_w(dim);
    const float scale[3] = {0.7f, 0.9f, 1.3f};
    for (auto& v : x) v = rng.next();
    for (auto& v : hc_fn) v = rng.next(-0.08f, 0.08f);
    for (auto& v : base) v = rng.next(-0.5f, 0.5f);
    for (auto& v : pre_in) v = rng.next(0.1f, 1.0f);
    for (auto& v : norm_w) v = rng.next(0.5f, 1.5f);

    std::vector<float> fpre(4), fpost(4), fcomb(16), fy, vpre(4), vpost(4), vcomb(16), vy;
    std::vector<uint16_t> fybf16, vybf16;
    std::vector<int8_t> fyq8, vyq8;
    std::vector<float> fyq8s, vyq8s;
    std::vector<uint8_t> fyq1, vyq1;
    if (flags & vjhcv2::kOutF32) { fy.assign(dim, -7.0f); vy.assign(dim, -9.0f); }
    if (flags & vjhcv2::kOutBf16) { fybf16.assign(dim, 0); vybf16.assign(dim, 0); }
    if (flags & vjhcv2::kOutQ8) { fyq8.assign(dim, 0xA5); vyq8.assign(dim, 0x5A); fyq8s.assign(nb, -3.0f); vyq8s.assign(nb, -5.0f); }
    if (flags & vjhcv2::kOutQ8_1) { fyq1.assign(static_cast<size_t>(nb) * 36u, 0xA5); vyq1.assign(static_cast<size_t>(nb) * 36u, 0x5A); }

    VjDs41HcPreFastArgs fa{};
    fa.x = reinterpret_cast<uint64_t>(x.data()); fa.hc_fn = reinterpret_cast<uint64_t>(hc_fn.data());
    fa.hc_scale = reinterpret_cast<uint64_t>(scale); fa.hc_base = reinterpret_cast<uint64_t>(base.data());
    fa.pre_in = reinterpret_cast<uint64_t>(pre_in.data());
    fa.norm_w = gamma_absorbed ? 0ull : reinterpret_cast<uint64_t>(norm_w.data());
    fa.pre = reinterpret_cast<uint64_t>(fpre.data()); fa.post = reinterpret_cast<uint64_t>(fpost.data());
    fa.comb = reinterpret_cast<uint64_t>(fcomb.data());
    fa.y = fy.empty() ? 0ull : reinterpret_cast<uint64_t>(fy.data());
    fa.ybf16 = fybf16.empty() ? 0ull : reinterpret_cast<uint64_t>(fybf16.data());
    fa.yq8 = fyq8.empty() ? 0ull : reinterpret_cast<uint64_t>(fyq8.data());
    fa.yq8s = fyq8s.empty() ? 0ull : reinterpret_cast<uint64_t>(fyq8s.data());
    fa.yq1 = fyq1.empty() ? 0ull : reinterpret_cast<uint64_t>(fyq1.data());
    fa.n = 1; fa.dim = dim; fa.iters = iters; fa.flags = flags; fa.hc_eps = hc_eps; fa.norm_eps = norm_eps;
    vjhcf::cpu::run(fa);

    VjDs41HcPreV2Args va{};
    std::memcpy(&va, &fa, sizeof va);
    va.pre = reinterpret_cast<uint64_t>(vpre.data()); va.post = reinterpret_cast<uint64_t>(vpost.data());
    va.comb = reinterpret_cast<uint64_t>(vcomb.data());
    va.y = vy.empty() ? 0ull : reinterpret_cast<uint64_t>(vy.data());
    va.ybf16 = vybf16.empty() ? 0ull : reinterpret_cast<uint64_t>(vybf16.data());
    va.yq8 = vyq8.empty() ? 0ull : reinterpret_cast<uint64_t>(vyq8.data());
    va.yq8s = vyq8s.empty() ? 0ull : reinterpret_cast<uint64_t>(vyq8s.data());
    va.yq1 = vyq1.empty() ? 0ull : reinterpret_cast<uint64_t>(vyq1.data());
    if (flags==vjhcv2::kOutF32) {
        if (!gamma_absorbed && dim==5120) {
            va.flags=flags|vjhcv2::kIsland;
            vjhcv2::cpu::run(va,49);
            CHECK(fpre==vpre && fpost==vpost && fcomb==vcomb && fy==vy);
            va.flags=flags;
            std::fill(vy.begin(),vy.end(),-9.f);
            std::fill(vpre.begin(),vpre.end(),0.f);
        }
        const auto before=vpre;
        va.flags|=vjhcv2::kCollapseOnly;
        vjhcv2::cpu::run(va);
        CHECK(vpre==before && fy==vy);
        va.flags=flags;
        va.y=0; // the mix dispatch cannot depend on the projection input
        vjhcv2::cpu::run(va,vjhcv2::kMixBlocks);
    } else vjhcv2::cpu::run(va);

    CHECK(fpre == vpre && fpost == vpost && fcomb == vcomb);
    if (flags & vjhcv2::kOutF32) CHECK(fy == vy);
    if (flags & vjhcv2::kOutBf16) CHECK(fybf16 == vybf16);
    if (flags & vjhcv2::kOutQ8) {
        CHECK(fyq8 == vyq8);
        CHECK(std::memcmp(fyq8s.data(), vyq8s.data(), nb * sizeof(float)) == 0);
    }
    if (flags & vjhcv2::kOutQ8_1) CHECK(fyq1 == vyq1);
    // Independent fp64 collapse/normalisation check on the fp32 image.
    if (flags & vjhcv2::kOutF32) {
        std::vector<double> yd(dim);
        double sy = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            double v = 0.0;
            for (uint32_t k = 0; k < 4u; ++k)
                v += static_cast<double>(pre_in[k]) * static_cast<double>(x[k * dim + d]);
            yd[d] = v; sy += v * v;
        }
        const double rsqrt = 1.0 / std::sqrt(sy / static_cast<double>(dim) + static_cast<double>(norm_eps));
        double err = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            const double g = gamma_absorbed ? 1.0 : static_cast<double>(norm_w[d]);
            const double ref = yd[d] * rsqrt * g;
            err = std::max(err, std::fabs(ref - static_cast<double>(vy[d])));
        }
        CHECK(err <= 1e-5);
    }
    std::printf("hc_pre_v2 d=%u flags=0x%x %s: exact=%d\n", dim, flags,
                gamma_absorbed ? "absorbed" : "gamma",
                int(fpre == vpre && fpost == vpost && fcomb == vcomb &&
                    ((!(flags & vjhcv2::kOutF32)) || fy == vy) &&
                    ((!(flags & vjhcv2::kOutQ8)) || fyq8 == vyq8) &&
                    ((!(flags & vjhcv2::kOutQ8_1)) || fyq1 == vyq1)));
}

void dispatch_case() {
    namespace vd = vegajet::vmds41;
    const char* oldv2 = std::getenv("VJ_DS41_HC_PRE_V2");
    const char* oldv1 = std::getenv("VJ_DS41_HC_PRE_FAST");
    const std::string s_v2 = oldv2 ? oldv2 : "", s_v1 = oldv1 ? oldv1 : "";
    ::unsetenv("VJ_DS41_HC_PRE_V2");
    ::unsetenv("VJ_DS41_HC_PRE_FAST");
    vd::HcPreFusedIn in{};
    in.x = 0x10000; in.hc_fn = 0x20000; in.hc_scale = 0x30000; in.hc_base = 0x40000;
    in.pre_in = 0x50000; in.norm_w = 0x60000; in.pre = 0x70000; in.post = 0x80000; in.comb = 0x90000;
    in.yq8 = 0xa0000; in.yq8s = 0xb0000; in.status = 0xc0000; in.scratch = 0xd0000;
    in.scratch_bytes = vd::kHcPreFastScratchBytes;
    in.n = 1; in.dim = 5120; in.iters = 20; in.flags = vd::kHcPreOutQ8;
    in.x_bytes = 5120ull * 16; in.pre_in_bytes = 16; in.pre_bytes = 16; in.post_bytes = 16; in.comb_bytes = 64;
    in.yq8_bytes = 5120; in.yq8s_bytes = 5120 / 8;
    vegajet::vmling::Dispatch d;
    CHECK(!vd::hc_pre_v2_on());
    CHECK(vd::hc_pre_v2_object_enabled("vj_ds41_hc_pre_fast.hsaco"));
    CHECK(!vd::hc_pre_v2_object_enabled(vd::kHcPreV2Object));
    for (const char* off : {"0", "off", "false", "no", ""}) {
        ::setenv("VJ_DS41_HC_PRE_V2", off, 1);
        CHECK(!vd::hc_pre_v2_on());
        CHECK(vd::pack_hc_pre_fused(in, &d, nullptr) && d.symbol == "vj_ds41_hc_pre_fused");
    }
    ::setenv("VJ_DS41_HC_PRE_V2", "1", 1);
    CHECK(vd::hc_pre_v2_on());
    CHECK(vd::hc_pre_v2_object_enabled(vd::kHcPreV2Object));
    CHECK(vd::pack_hc_pre_fused(in, &d, nullptr));
    CHECK(d.symbol == vd::kHcPreV2Symbol && d.object == vd::kHcPreV2Object);
    CHECK(d.wg_x == 256 && d.grid_x == vd::kHcPreV2Blocks * 256 && d.grid_y == 1 && d.grid_z == 1);
    CHECK(d.kernarg_bytes == 152 && d.args.size() == 152);
    auto bad = in; bad.scratch = 0; CHECK(!vd::pack_hc_pre_fused(bad, &d, nullptr));
    bad = in; bad.scratch_bytes = vd::kHcPreFastScratchBytes - 1; CHECK(!vd::pack_hc_pre_fused(bad, &d, nullptr));
    bad = in; bad.status = 0; CHECK(vd::pack_hc_pre_fused(bad, &d, nullptr) && d.symbol == "vj_ds41_hc_pre_fused");
    if (oldv2) ::setenv("VJ_DS41_HC_PRE_V2", s_v2.c_str(), 1); else ::unsetenv("VJ_DS41_HC_PRE_V2");
    if (oldv1) ::setenv("VJ_DS41_HC_PRE_FAST", s_v1.c_str(), 1); else ::unsetenv("VJ_DS41_HC_PRE_FAST");
    std::puts("hc_pre_v2 dispatch: default-off V2 object gated; 44-WG 152 B selection PASS");
}
}  // namespace

int main() {
    for (uint32_t seed = 1; seed <= 3u; ++seed) {
        run_case(5120u, seed, vjhcv2::kOutF32, false);
        run_case(5120u, seed, vjhcv2::kOutF32, true);
        run_case(5120u, seed, vjhcv2::kOutQ8, false);
        run_case(5120u, seed, vjhcv2::kOutQ8, true);
        run_case(5120u, seed, vjhcv2::kOutQ8_1, false);
        run_case(5120u, seed, vjhcv2::kOutF32 | vjhcv2::kOutBf16 | vjhcv2::kOutQ8 | vjhcv2::kOutQ8_1, false);
    }
    run_case(1280u, 77u, vjhcv2::kOutF32 | vjhcv2::kOutQ8, false);
    dispatch_case();
    if (fails) { std::printf("test_ds41_hc_pre_v2_parity: %d FAILED\n", fails); return 1; }
    std::puts("test_ds41_hc_pre_v2_parity: PASS");
    return 0;
}
