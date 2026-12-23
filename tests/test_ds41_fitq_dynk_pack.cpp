// SPDX-License-Identifier: AGPL-3.0-only
// Rung 2a host packer: vmds41::pack_fitq_route with and without the dynamic-k policy.
//  * abi == 0 (VJ_DS41_RAW_DYNK_MIN unset) packs byte-identical stock dispatches;
//  * dynk stages 7 / 12 / 8 / 15 keep the stock grid, block and by-value prefix, append the router
//    weights VA and the 16-byte policy, and select the dynk symbol + object;
//  * bad weights / policies fail closed; grouped (M > 1) routes never pick a dynk object.
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_fitq_dynk_abi.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace {
int failures = 0;
#define CHECK(c)                                                                                       \
    do {                                                                                               \
        if (!(c)) {                                                                                    \
            ++failures;                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                          \
        }                                                                                              \
    } while (0)

using vegajet::vmling::Dispatch;
namespace vmds41 = vegajet::vmds41;

vmds41::FitqRoute route(uint32_t m = 1) {
    vmds41::FitqRoute r{0x100000000ull, 0x200000000ull, 0x300000000ull, 0x400000000ull, 0x500000000ull,
                        0x600000000ull, 224, m};
    return r;
}

bool pack(unsigned stage, const vmds41::FitqRoute& r, Dispatch* d) {
    std::string why;
    *d = Dispatch{};
    return vmds41::pack_fitq_route(stage, r, d, &why);
}

template<class T> T as(const Dispatch& d) {
    T v{};
    std::memcpy(&v, d.args.data(), sizeof v);
    return v;
}

void stage_case(unsigned stage, const char* sym, const char* obj, size_t bytes, size_t prefix) {
    const auto stock_r = route();
    Dispatch stock, same, dk;
    CHECK(pack(stage, stock_r, &stock));
    // Explicit abi = 0 is the stock route, byte for byte.
    auto zero = route();
    zero.weights = 0x700000000ull;
    zero.dynk = fitq_dynk::Policy{2, 0.8f, 1, 0};
    CHECK(pack(stage, zero, &same));
    CHECK(same.symbol == stock.symbol && same.object == stock.object && same.args == stock.args &&
          same.grid_x == stock.grid_x && same.grid_y == stock.grid_y && same.wg_x == stock.wg_x);
    auto r = route();
    r.weights = 0x700000040ull;
    r.dynk = fitq_dynk::Policy{2, 0.8f, 1, fitq_dynk::abi_v1};
    CHECK(pack(stage, r, &dk));
    CHECK(dk.symbol == sym && dk.object == obj);
    CHECK(dk.kernarg_bytes == bytes && dk.args.size() == bytes);
    CHECK(dk.grid_x == stock.grid_x && dk.grid_y == stock.grid_y && dk.grid_z == stock.grid_z && dk.wg_x == stock.wg_x);
    // The stock by-value struct is the unchanged prefix of the dynk struct.
    CHECK(prefix <= stock.args.size() && std::memcmp(dk.args.data(), stock.args.data(), prefix) == 0);
    // Bad inputs fail closed.
    for (auto bad : {fitq_dynk::Policy{0, 0.8f, 1, fitq_dynk::abi_v1}, fitq_dynk::Policy{7, 0.8f, 1, fitq_dynk::abi_v1},
                     fitq_dynk::Policy{2, 0.8f, 2, fitq_dynk::abi_v1}, fitq_dynk::Policy{2, 0.8f, 1, 0x1234}}) {
        auto b = r;
        b.dynk = bad;
        Dispatch x;
        CHECK(!pack(stage, b, &x));
    }
    for (uint64_t w : {0ull, 0x700000002ull}) {
        auto b = r;
        b.weights = w;
        Dispatch x;
        CHECK(!pack(stage, b, &x));
    }
}
} // namespace

int main() {
    using namespace fitq_dynk;
    // GU (stage 7): 48 x 6 groups of 256, GuArgs (88 B) + weights + policy.
    stage_case(vmds41::kFitqGuStage, kGuSymbol, kGuObject, sizeof(GuArgs), sizeof(fitq_hdr::GuArgs));
    {
        auto r = route();
        r.weights = 0x700000040ull;
        r.dynk = Policy{3, 0.75f, 0, abi_v1};
        Dispatch d;
        CHECK(pack(vmds41::kFitqGuStage, r, &d));
        const auto a = as<GuArgs>(d);
        CHECK(a.weights == r.weights && a.policy.kmin == 3 && a.policy.thresh == 0.75f && a.policy.renorm == 0 &&
              a.policy.abi == abi_v1 && a.base.gate.ids == r.ids && a.base.gate.experts == 224);
        CHECK(d.wg_x == 256 && d.grid_y == 6);
    }
    // Bridge (stage 12): 1 x 6 groups of 384; GuBridge (40 B) + ids + weights + experts + policy.
    stage_case(vmds41::kFitqScalarBridgeStage, kBridgeSymbol, kBridgeObject, sizeof(BridgeArgs),
               sizeof(fitq_verify::GuBridge));
    {
        auto r = route();
        r.weights = 0x700000040ull;
        r.dynk = Policy{2, 0.8f, 1, abi_v1};
        Dispatch d;
        CHECK(pack(vmds41::kFitqScalarBridgeStage, r, &d));
        const auto a = as<BridgeArgs>(d);
        CHECK(a.ids == r.ids && a.weights == r.weights && a.experts == 224 && a.reserved == 0 && a.policy.kmin == 2);
    }
    // Down H128 (stage 8, 512 threads) and raw down H128 (stage 15, 256 threads): RoutedArgs (88 B) + weights + policy.
    stage_case(vmds41::kFitqDownH128Stage, kDownSymbol, kDownObject, sizeof(DownArgs), sizeof(fitq_hdr::RoutedArgs));
    stage_case(vmds41::kFitqRawDownH128Stage, kRawDownSymbol, kRawDownObject, sizeof(DownArgs),
               sizeof(fitq_hdr::RoutedArgs));
    {
        Dispatch a, b;
        auto r = route();
        r.weights = 0x700000040ull;
        r.dynk = Policy{2, 0.8f, 1, abi_v1};
        CHECK(pack(vmds41::kFitqDownH128Stage, r, &a) && pack(vmds41::kFitqRawDownH128Stage, r, &b));
        CHECK(a.wg_x == 512 && b.wg_x == 256 && a.grid_y == 6 && b.grid_y == 6);
        CHECK(as<DownArgs>(b).weights == r.weights && as<DownArgs>(b).base.ids == r.ids);
    }
    // Grouped verify routes (M > 1) never pick a dynk object, even with a policy attached.
    for (unsigned stage : {vmds41::kFitqGuStage, vmds41::kFitqDownH128Stage}) {
        auto r = route(2);
        r.weights = 0x700000040ull;
        r.dynk = Policy{2, 0.8f, 1, abi_v1};
        Dispatch d;
        if (pack(stage, r, &d)) CHECK(d.symbol.find("dynk") == std::string::npos);
    }
    if (failures) {
        std::fprintf(stderr, "test_ds41_fitq_dynk_pack: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_ds41_fitq_dynk_pack: PASS (stages 7/12/8/15, stock abi-0 byte-identical)\n");
    return 0;
}
