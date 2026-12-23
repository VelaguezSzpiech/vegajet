// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity + dispatch gate for VJ_DS41_OLORA_W4_V2=1 (vj_mla_olora_w4_v2):
//   * default-off env gating (unset / 0 / off / false / no keep the old W4 symbols; loader probes only when on);
//   * 240-WG geometry for the production 1024-row / 3-4 group TP shards;
//   * output parity (<=1e-5 fp32, byte-equal bf16) vs the old 16-row/WG W4 kernel on production dg=4096 and tails,
//     plus a negative control.
#include "tests/ds41_olora_emu_shim.h"
#undef __launch_bounds__
#define __launch_bounds__(...)
#define VJ_CPU_EMU 1
#define VJ_MLA_PART 6
#include "ops/kernels/vj_mla_olora_sliding_delta.hip"
#include "core/vm_ds41_dispatch.hpp"
#include "core/quant_repacker.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" int vj_test_ref_olora_w4_launch(const void* o, const void* w, void* out, uint32_t m, uint32_t groups,
                                          uint32_t R, uint32_t dg, uint32_t o_stride, uint32_t out_stride,
                                          uint32_t flags);

namespace {
int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

std::vector<uint8_t> make_w4(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    std::vector<float> f(static_cast<size_t>(rows) * cols);
    for (float& x : f) x = dist(rng);
    const auto p = vegajet::quant::pack_f32_to_vj_q4_dot8(f.data(), rows, cols, false);
    std::vector<uint8_t> image(p.qs.size() * 4 + p.ds.size() * 2);
    std::memcpy(image.data(), p.qs.data(), p.qs.size() * 4);
    std::memcpy(image.data() + p.qs.size() * 4, p.ds.data(), p.ds.size() * 2);
    return image;
}

void run_case(uint32_t groups, uint32_t R, uint32_t dg, uint32_t m, uint32_t flags, uint32_t seed,
              uint32_t first_group = 0, uint32_t physical_groups = 0) {
    namespace vd = vegajet::vmds41;
    const uint64_t rows = uint64_t(groups) * R;
    const auto img = make_w4(static_cast<uint32_t>(rows), dg, seed);
    const uint32_t o_stride = (physical_groups ? physical_groups : groups) * dg;
    const uint32_t out_stride = (physical_groups ? physical_groups : groups) * R;
    std::mt19937 rng(seed + 19u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> o(static_cast<size_t>(m) * o_stride);
    for (auto& v : o) v = vjdelta::f2bf(dist(rng));
    const uint32_t width = (flags & vd::kFlagOutF32) ? 4u : 2u;
    std::vector<uint8_t> ref(static_cast<size_t>(m) * out_stride * width, 0xA5);
    std::vector<uint8_t> got = ref;
    const size_t group_offset = size_t(first_group) * dg;
    for (uint32_t t = 0; t < m; ++t) {
        CHECK(vj_test_ref_olora_w4_launch(o.data() + t * o_stride + group_offset, img.data(),
                                         ref.data() + t * out_stride * width, 1, groups, R, dg,
                                         o_stride, out_stride, flags) == 0);
    }

    vd::WoAIn w{};
    w.o = reinterpret_cast<uint64_t>(o.data() + group_offset); w.o_bytes = (o.size() - group_offset) * 2;
    w.wo_a = reinterpret_cast<uint64_t>(img.data()); w.wo_a_bytes = img.size();
    w.out = reinterpret_cast<uint64_t>(got.data()); w.out_bytes = got.size();
    w.m = m; w.groups = groups; w.R = R; w.dg = dg; w.o_stride = o_stride; w.out_stride = out_stride;
    w.flags = flags; w.w4 = true;
    vegajet::vmling::Dispatch d;
    CHECK(vd::pack_wo_a(w, &d, nullptr) && d.symbol == vd::kWoAW4V2Symbol && d.object == vd::kWoAW4V2Object);
    CHECK(d.wg_x == 256 && d.grid_y == groups && d.grid_z == m);
    uint32_t packed_flags = 0;
    CHECK(d.args.size() == 48);
    if (d.args.size() != 48) return;
    std::memcpy(&packed_flags, d.args.data() + 44, 4);
#ifdef TEST_WOA_V3
    CHECK(packed_flags == (flags | 4u) && d.grid_x == R / 8 * 256);
#endif
    vj_emu_launch(dim3(d.grid_x / d.wg_x, d.grid_y, d.grid_z), dim3(d.wg_x), true, [&] {
        vjdelta::vj_mla_olora_w4_v2(reinterpret_cast<const uint16_t*>(w.o),
                                    reinterpret_cast<const uint8_t*>(w.wo_a),
                                    reinterpret_cast<void*>(w.out), w.m, w.R, w.dg, w.o_stride, w.out_stride, packed_flags);
    });
#ifdef TEST_WOA_V3
    CHECK(ref == got);
#endif
    if (flags & vd::kFlagOutF32) {
        const size_t n = static_cast<size_t>(m) * out_stride;
        const float* a = reinterpret_cast<const float*>(ref.data());
        const float* b = reinterpret_cast<const float*>(got.data());
        float max_err = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            if (i % out_stride < rows) {
                CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
                max_err = std::max(max_err, std::fabs(a[i] - b[i]));
            } else {
                CHECK(std::memcmp(&a[i], &b[i], 4) == 0);
            }
        }
        CHECK(std::isfinite(max_err) && max_err <= 1e-5f);
        std::printf("olora_w4_v2 g=%u R=%u dg=%u m=%u F32: max_abs=%.3g grid=%ux%u\n",
                    groups, R, dg, m, max_err, d.grid_x / d.wg_x, d.grid_y);
    } else {
        CHECK(ref == got);
        std::printf("olora_w4_v2 g=%u R=%u dg=%u m=%u BF16: exact=%d\n", groups, R, dg, m, int(ref == got));
    }
    if (!got.empty()) {
        got[got.size() / 2] ^= 1u;
        CHECK(got != ref);
    }
}

void dispatch_gate() {
    namespace vd = vegajet::vmds41;
    const char* oldv = std::getenv("VJ_DS41_OLORA_W4_V2");
    const std::string olds = oldv ? oldv : "";
    ::unsetenv("VJ_DS41_OLORA_W4_V2");
    CHECK(!vd::olora_w4_v2_on());
    CHECK(!vd::olora_w4_v2_object_enabled(vd::kWoAW4V2Object));
    CHECK(vd::olora_w4_v2_object_enabled(vd::kWoAW4Object));
    for (const char* off : {"0", "off", "false", "no", ""}) {
        ::setenv("VJ_DS41_OLORA_W4_V2", off, 1);
        CHECK(!vd::olora_w4_v2_on());
        CHECK(!vd::olora_w4_v2_object_enabled(vd::kWoAW4V2Object));
    }
    ::setenv("VJ_DS41_OLORA_W4_V2", "1", 1);
    CHECK(vd::olora_w4_v2_on());
    CHECK(vd::olora_w4_v2_object_enabled(vd::kWoAW4V2Object));
    // Production TP shards: groups 3/4 at R=1024 must land on exactly 240 WGs.
    for (uint32_t groups : {3u, 4u}) {
        vd::WoAIn w{};
        w.o = 0x100000; w.wo_a = 0x200000; w.out = 0x300000;
        w.o_bytes = uint64_t(groups) * 4096u * 2u;
        w.wo_a_bytes = vd::woa_w4_image_bytes(groups, 1024u, 4096u);
        w.out_bytes = uint64_t(groups) * 1024u * 4u;
        w.m = 1; w.groups = groups; w.R = 1024; w.dg = 4096; w.o_stride = groups * 4096u;
        w.out_stride = groups * 1024u; w.flags = vd::kFlagOutF32; w.w4 = true;
        vegajet::vmling::Dispatch d;
        CHECK(vd::pack_wo_a(w, &d, nullptr));
        CHECK(d.symbol == vd::kWoAW4V2Symbol && d.object == vd::kWoAW4V2Object);
        CHECK(d.grid_x / d.wg_x * d.grid_y == 240u);
    }
    if (oldv) ::setenv("VJ_DS41_OLORA_W4_V2", olds.c_str(), 1); else ::unsetenv("VJ_DS41_OLORA_W4_V2");
    std::puts("olora_w4_v2 dispatch: default-off gated; 240-WG production geometry PASS");
}
}  // namespace

int main() {
    ::unsetenv("VJ_DS41_TRUNK_WOA_V3");
#ifdef TEST_WOA_V3
    ::unsetenv("VJ_DS41_OLORA_W4_V2");
    ::setenv("VJ_DS41_TRUNK_WOA_V3", "1", 1);
    run_case(2, 32, 4096, 1, 3, 43);
    run_case(1, 16, 4096, 1, 0, 44, 1, 3);
    for (unsigned rows : {5120u, 32768u, 25600u}) {
        vegajet::vmds41::TrunkGemvIn t{};
        t.w = t.ws = t.x = t.y = 4096;
        t.rows = rows; t.cols = 1280; t.fuse_q = true;
        t.x_bytes = t.cols * 4; t.y_bytes = rows * 4;
        vegajet::vmling::Dispatch d;
        CHECK(vegajet::vmds41::pack_trunk_gemv(t, &d, nullptr));
        const unsigned n = d.grid_x / 256, tasks = rows / 8;
        CHECK(n && n <= 360 && (tasks + n - 1) / n == (tasks + 359) / 360);
    }
    return fails != 0;
#endif
    ::setenv("VJ_DS41_OLORA_W4_V2", "1", 1);
    run_case(2u, 64u, 4096u, 1u, vegajet::vmds41::kFlagOutF32, 31u);
    run_case(1u, 19u, 1088u, 1u, vegajet::vmds41::kFlagOutF32, 32u);
    run_case(2u, 21u, 4128u, 2u, vegajet::vmds41::kFlagOutF32, 33u);
    run_case(1u, 7u, 1056u, 1u, 0u, 34u);
    // TP-local projection starts inside the full token slot; output also has padding.
    run_case(1u, 7u, 1056u, 5u, vegajet::vmds41::kFlagOutF32, 35u, 1u, 3u);
    ::unsetenv("VJ_DS41_OLORA_W4_V2");
    dispatch_gate();
    if (fails) { std::printf("test_ds41_olora_w4_v2_parity: %d FAILED\n", fails); return 1; }
    std::puts("test_ds41_olora_w4_v2_parity: PASS");
    return 0;
}
