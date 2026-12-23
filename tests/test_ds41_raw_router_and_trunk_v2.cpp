// SPDX-License-Identifier: AGPL-3.0-only
// Offline: exercise the production packers and shared kernel arithmetic, not a GPU runtime.
#define VJ_DS41_ROUTER_CPU_EMU
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU
#include "ops/kernels/vj_ds41_raw_router_136_v2.hip"
#include "ops/kernels/vj_ds41_trunk_gemv_b_v2.hip"
#include "core/vm_ds41_dispatch.hpp"
#include "tests/ds41_router_r3k6_host.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
using vegajet::vmling::Dispatch;
namespace d = vegajet::vmds41;
namespace r = vjrawrouter;
namespace t = vjtrunkv2;
namespace b = vjds41trunk_b;

constexpr auto RouterEnv = "VJ_DS41_RAW_ROUTER_136_V2", TrunkEnv = "VJ_DS41_TRUNK_B_V2";
constexpr uint32_t LogitStride = 384, SlotStride = 8;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

uint64_t va(const void* ptr) { return reinterpret_cast<uint64_t>(ptr); }

template <class T>
T unpack(const Dispatch& d) {
    CHECK(d.args.size() == sizeof(T) && d.kernarg_bytes == sizeof(T));
    T out;
    std::memcpy(&out, d.args.data(), sizeof(out));
    return out;
}

Dispatch pack(const d::RouterIn& in) {
    Dispatch out;
    std::string err;
    CHECK(d::pack_router(in, &out, &err));
    return out;
}

Dispatch pack(const d::TrunkGemvIn& in) {
    Dispatch out;
    std::string err;
    CHECK(d::pack_trunk_gemv(in, &out, &err));
    return out;
}

void same(const Dispatch& x, const Dispatch& y) {
    CHECK(x.object == y.object && x.symbol == y.symbol && x.args == y.args &&
          x.grid_x == y.grid_x && x.grid_y == y.grid_y && x.grid_z == y.grid_z && x.wg_x == y.wg_x);
}

void dispatch_and_probe() {
    d::RouterIn ri;
    ri.logits = 0x1000; ri.bias = 0x2000; ri.ids = 0x3000; ri.weights = 0x4000; ri.k_eff = 0x5000;
    ri.logits_bytes = LogitStride * 4; ri.bias_bytes = r::kExperts * 4;
    ri.ids_bytes = ri.weights_bytes = SlotStride * 4;
    ri.top_k = r::kTopK; ri.n_experts = r::kExperts; ri.slot_stride = SlotStride;
    ri.raw_v2 = true;
    d::TrunkGemvIn ti;
    ti.w = 0x10000; ti.ws = 0x20000; ti.x = 0x30000; ti.xs = 0x40000; ti.y = 0x50000;
    ti.rows = 1707; ti.cols = 1024; ti.x_bytes = 1024; ti.xs_bytes = 256; ti.y_bytes = 4ull * ti.rows;
    ti.raw_v2 = true;
    ::unsetenv(RouterEnv);
    ::unsetenv(TrunkEnv);
    const auto oldr = pack(ri), oldt = pack(ti);
    CHECK(oldr.symbol == vj_r3k6::kSymbol && oldt.symbol == std::string("vj_ds41_trunk_gemv_b"));
    for (unsigned mask = 0; mask <= 4; ++mask) {
        // mask 4 means both unset. The callback is the real loader's entry
        // to path construction/probing/loading, not just a dispatch check.
        if (mask < 4) {
            ::setenv(RouterEnv, mask & 1 ? "1" : "0", 1);
            ::setenv(TrunkEnv, mask & 2 ? "1" : "0", 1);
        } else {
            ::unsetenv(RouterEnv);
            ::unsetenv(TrunkEnv);
        }
        std::vector<std::string> probes, want;
        if (mask & 1) want.emplace_back(r::kObject);
        if (mask & 2) want.emplace_back(t::kObject);
        CHECK(d::load_raw_m1_v2_objects([&](const char* path) { probes.emplace_back(path); return true; }));
        CHECK(probes == want);
        if (mask & 1) {
            const auto rd = pack(ri);
            CHECK(rd.symbol == r::kSymbol && rd.object == r::kObject && rd.grid_x == 64 && rd.wg_x == 64);
            auto a = unpack<r::Args>(rd);
            CHECK(a.logits == ri.logits && a.bias == ri.bias && a.ids == ri.ids && a.weights == ri.weights && a.k_eff_out == ri.k_eff);
            CHECK(a.logits_stride == LogitStride && a.slot_stride == SlotStride && a.n_tokens == 1);
        } else same(pack(ri), oldr);
        if (mask & 2) {
            const auto td = pack(ti);
            CHECK(td.symbol == t::kSymbol && td.object == t::kObject && td.wg_x == 256 && td.grid_x == 214u * 256);
            CHECK(td.args == oldt.args);
        } else same(pack(ti), oldt);
    }
    ::setenv(RouterEnv, "1", 1);
    ::setenv(TrunkEnv, "1", 1);
    const auto router_fallback = [](d::RouterIn in) {
        const auto got = pack(in);
        in.raw_v2 = false;
        same(got, pack(in));
    };
    auto in = ri;
    in.top_p = 0.9f; router_fallback(in);
    in.top_p = 1.0f; router_fallback(in);  // only the plan normalizes 1.0 to the off sentinel
    in = ri; in.max_experts = 5; router_fallback(in);
    in = ri; in.n_experts = 137; router_fallback(in);
    in = ri; in.bias_bytes -= 4; router_fallback(in);
    in = ri; in.logits_bytes += 1; router_fallback(in);
    in = ri; in.n_tokens = 2; in.logits_bytes *= 2; in.ids_bytes *= 2; in.weights_bytes *= 2; router_fallback(in);
    in = ri; in.max_experts = 6; in.k_eff = 0;
    CHECK(unpack<r::Args>(pack(in)).k_eff_out == 0);

    ti.fuse_q = true; ti.x_bytes = 4ull * ti.cols; ti.xs = ti.xs_bytes = 0;
    CHECK(unpack<b::TrunkGemvBArgs>(pack(ti)).flags == b::kFlagFuseQ);
    ti.fmt = d::kTrunkW4A8;
    CHECK(pack(ti).symbol == oldt.symbol);
    ti.fmt = d::kTrunkQ8;
    CHECK(pack(ti).symbol == oldt.symbol);
    ti.fmt = d::kTrunkW4A4; ti.fuse_q = false; ti.cols = 3072; ti.x_bytes = ti.cols / 2;
    ti.xs = 0x40000; ti.xs_bytes = ti.cols / 4; ti.partials = 0x60000; ti.counters = 0x70000;
    ti.partials_bytes = d::kTrunkSplitPartialsStride; ti.counters_bytes = d::kTrunkSplitCountersBytes;
    CHECK(pack(ti).symbol == t::kSymbol);  // auto Split-K replaced at the selected site (no atomics)
    ti.split_k = 2;
    CHECK(pack(ti).symbol == "vj_ds41_trunk_gemv_sk");  // explicit Split-K remains unchanged
    std::puts("loader/dispatch: unset and =0: zero probes; toggles independent; ineligible shapes/options unchanged");
}

void router_parity() {
    std::mt19937 rng(0x136);
    std::array<float, 3 * LogitStride> logits;
    std::array<float, r::kExperts> bias;
    std::array<int32_t, 3 * SlotStride> ids, ref_ids;
    std::array<float, 3 * SlotStride> weights, ref_weights;
    std::array<int32_t, 4> count;
    d::RouterIn in;
    in.logits = va(logits.data()); in.bias = va(bias.data()); in.ids = va(ids.data()); in.weights = va(weights.data());
    in.k_eff = va(count.data()); in.logits_bytes = LogitStride * 4; in.bias_bytes = sizeof(bias);
    in.ids_bytes = in.weights_bytes = SlotStride * 4; in.n_experts = r::kExperts; in.top_k = r::kTopK;
    in.slot_stride = SlotStride; in.route_scale = 1.5f; in.raw_v2 = true;
    for (int c = 0; c < 202; ++c) {
        logits.fill(10000.0f);  // poison the unused 248 entries in every row
        in.gate_temp = c % 2 ? 0.875f : 1.0f;
        for (auto& x : bias) x = c == 0 ? 0.0f : (int(rng() % 129u) - 64) * (1.0f / 32.0f);
        for (uint32_t m = 0; m < 3; ++m) {
            for (uint32_t e = 0; e < r::kExperts; ++e) {
                logits[m * LogitStride + e] = c == 0 ? 0.0f : c == 1
                    ? (e >= 128 && e != 128 + m ? 24.0f : -10.0f)
                    : (int(rng() % 4097u) - 2048) * (1.0f / 64.0f);
            }
        }
        ids.fill(-7); ref_ids.fill(-7); weights.fill(-7.0f); ref_weights.fill(-7.0f); count.fill(0);
        auto a = unpack<r::Args>(pack(in));
        // Launch contract is M=1. Replay the row body across adjacent padded
        // rows as well: M=1 alone cannot detect an incorrect stride.
        a.n_tokens = c == 0 ? 1u : 3u;
        for (uint32_t m = 0; m < a.n_tokens; ++m) {
            int picked[r::kTopK];
            float raw[r::kTopK];
            vj_r3k6::host::select(logits.data() + m * LogitStride, bias.data(), r::kExperts, r::kTopK,
                                  in.gate_temp, picked, raw);
            const float denom = vj_router_weight_denom<r::kTopK>(raw, r::kTopK);
            for (uint32_t j = 0; j < r::kTopK; ++j) {
                ref_ids[m * SlotStride + j] = picked[j];
                ref_weights[m * SlotStride + j] = vj_router_weight(raw[j], denom, in.route_scale);
            }
            r::run(a, m, 0);
            CHECK(count[m] == 6);
        }
        r::run(a, a.n_tokens, 0);
        CHECK(count[a.n_tokens] == 0 && ids == ref_ids && std::memcmp(&weights, &ref_weights, sizeof(weights)) == 0);
        if (c == 1) {
            a.logits_stride = r::kExperts;  // deliberate corruption: now row one reads padding
            a.k_eff_out = 0;
            count[1] = -9;
            r::run(a, 1, 0);
            CHECK(count[1] == -9 && ids != ref_ids);
        }
    }
    std::puts("router R3/K6 CPU replay: 136-in-384, exact top-6 IDs/weight bits, max_abs=0, k_eff=6; wrong stride detected");
}

void trunk_parity(uint32_t rows, uint32_t cols, bool fused) {
    std::mt19937 rng(rows + cols + fused);
    const uint32_t nb = cols / 32;
    std::vector<uint4> w(size_t(rows) * nb), x(nb);
    std::vector<uint16_t> ws(w.size());
    std::vector<float> xs(2 * nb), xf(cols), ref(rows + 1, -87.0f), got = ref;
    const auto fill_codes = [&](auto& vec) {
        for (auto& z : vec) z = make_uint4(rng(), rng(), rng(), rng());
    };
    fill_codes(w); fill_codes(x);
    for (auto& s : ws) s = static_cast<uint16_t>((rng() & 1023u) | 0x2c00u); // finite fp16 scales
    for (uint32_t i = 0; i < nb; ++i) {
        xs[2 * i] = (1 + rng() % 511u) / 512.0f;
        xs[2 * i + 1] = -12345.0f;  // float2's second component is not a scale
    }
    for (auto& v : xf) v = (int(rng() % 8191u) - 4095) / 4096.0f;
    d::TrunkGemvIn in;
    in.w = va(w.data()); in.ws = va(ws.data()); in.x = fused ? va(xf.data()) : va(x.data());
    in.xs = fused ? 0 : va(xs.data()); in.y = va(got.data());
    in.x_bytes = fused ? cols * 4ull : cols / 2u; in.xs_bytes = fused ? 0 : nb * 8ull; in.y_bytes = rows * 4ull;
    in.rows = rows; in.cols = cols; in.fuse_q = fused; in.raw_v2 = true;
    auto a = unpack<b::TrunkGemvBArgs>(pack(in));
    t::cpu_run(a);
    a.y = va(ref.data());
    b::vj_ds41_trunk_gemv_b_cpu(a, 0);
    CHECK(got.back() == -87.0f && std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);
    if (cols == 1024 && rows == 1707) {
        a.y = va(got.data());
        // A changed but valid first row's weight image must fail the exact oracle.
        std::fill_n(ws.begin(), nb, 0);
        t::cpu_run(a);
        CHECK(got[0] != ref[0]);
    }
    std::printf("trunk W4A4 CPU replay: N=%u K=%u (%s), max_abs=0, exact bits\n", rows, cols, fused ? "fused Q" : "packed Q");
}
}  // namespace

int main() {
    dispatch_and_probe();
    router_parity();
    trunk_parity(1707, 1024, false);
    trunk_parity(5120, 1024, false);
    trunk_parity(1707, 1280, false);  // 32+8 blocks
    trunk_parity(1707, 2816, true);   // K-strip shape with incomplete final half-wave
    trunk_parity(5120, 8192, false); // full slabs + tail
    trunk_parity(5120, 8192, true);
}
