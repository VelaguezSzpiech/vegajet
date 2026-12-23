// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only production lowering -> weight upload/bind -> M=1 AQL capture.
#include "core/ds41_bringup.hpp"
#include "core/preflight_guards.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_engine.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_mla_attn_abi.hpp"
#include "tests/ds41_attn_bind_fixture.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <tuple>
#include <unistd.h>

namespace vegajet::vmengine {
struct Ds41PrefillSafetyTest {
    static bool step(VmEngine& engine, uint32_t pos, std::string* why) {
        int32_t next = -1;
        return engine.step(*engine.replicas()[0], 7, pos, &next, why) && next == 11;
    }
};
}

namespace {
using namespace vegajet;
using namespace vmplan;
using namespace vjds41spec;
namespace ve = vmengine;
using namespace ds41_attn_test;
constexpr uint64_t kWin = 128ull * 528;

bool span(const kfd::KfdArena& arena, uint64_t va, uint64_t bytes) {
    return va && bytes && va >= arena.slab.va && bytes <= arena.slab.size && va - arena.slab.va <= arena.slab.size - bytes;
}
bool disjoint(uint64_t a, uint64_t na, uint64_t b, uint64_t nb) { return a + na <= b || b + nb <= a; }

template <class T> T args(const kfd::TokenLaunch& l) {
    T a{};
    VJ_CHECK(l.direct_kernarg && l.direct_bytes == sizeof(a));
    std::memcpy(&a, l.direct_kernarg, sizeof(a));
    return a;
}

struct Result {
    std::array<std::vector<std::tuple<int32_t, uint16_t, uint32_t>>, kTp> collectives;
    std::array<std::vector<uint8_t>, kTp> image;
    size_t dispatches = 0;
};

Result run(const Fixture& f, const char* toggle) {
    if (toggle) ::setenv("VJ_DS41_FUSE_ATTN_CHAIN", toggle, 1);
    else ::unsetenv("VJ_DS41_FUSE_ATTN_CHAIN");
    const bool fused = toggle && !std::strcmp(toggle, "1");
    TokenPlan plan = plan_of();
    universal::FormatDecision formats;
    formats.dense = kQ8; formats.expert = quant::NativeFormat::VJ_Q3_DOT8;
    auto ex = universal::make_pack_executor(f.path, f.desc, f.model, f.tensors, formats, kArena);
    auto be = std::make_shared<ve::MockBackend>(kTp, kArena, [](const auto&) { return 11; });
    ve::Options o;
    o.tp = kTp; o.ctx = kCtx; o.plan_override = std::make_shared<const TokenPlan>(plan);
    o.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{7}; };
    o.detokenize = [](int32_t) { return std::string(); };
    std::string why;
    auto engine = ve::VmEngine::create(*ex, be, o, &why);
    if (!engine) std::fprintf(stderr, "bind: %s\n", why.c_str());
    VJ_CHECK(engine);
    constexpr uint32_t pos = 129;  // ring wrap, split-KV grid, ratio-2 group origin 128
    const bool stepped = ve::Ds41PrefillSafetyTest::step(*engine, pos, &why);
    if (!stepped) std::fprintf(stderr, "step: %s\n", why.c_str());
    VJ_CHECK(stepped);
    const auto& ranks = engine->replicas()[0]->st;
    Result result;
    result.dispatches = ranks[0].launches.size();
    for (uint32_t r = 0; r < kTp; ++r) {
        const auto& s = ranks[r];
        const auto& arena = be->arena(r);
        const auto& tl = s.launches;
        const auto& capture = be->state()[r];
        VJ_CHECK(tl.size() == plan.launches.size() && tl.size() == result.dispatches);
        VJ_CHECK(capture.doorbells == 1 && capture.packets == tl.size() + 1);
        VJ_CHECK(capture.packets < 2048 && tl.size() + 2 < 2048);
        VJ_CHECK(capture.ring[tl.size()].header == kfd::make_aql_header(kfd::kPacketTypeBarrierAnd, true,
                                                                     kfd::kFenceScopeSystem, kfd::kFenceScopeSystem));
        const uint32_t heads = r == 0 ? 22 : 21;
        std::array<MlaLatentArgs, kLayers> csa{};
        std::array<RopeRingFusedArgs, kLayers> ring{};
        std::array<uint64_t, kLayers> chain_qh{};
        std::vector<preflight_guards::Bar0DispatchCheck> guard;
        std::vector<std::pair<uint64_t, uint64_t>> slots;
        auto& image = result.image[r];
        for (size_t i = 0; i < tl.size(); ++i) {
            const auto& l = tl[i];
            const auto& a = plan.launches[s.launch_plan_li.empty() ? i : s.launch_plan_li.at(i)];
            const auto& pkt = capture.ring[i];
            const uint64_t kb = l.direct_bytes ? capture.mem.at(l.kernarg).size() : ve::kKernargBytes;
            VJ_CHECK(span(arena, l.kernarg, kb) && pkt.kernarg_address == l.kernarg);
            for (const auto& [va, bytes] : slots) VJ_CHECK(disjoint(va, bytes, l.kernarg, kb));
            slots.emplace_back(l.kernarg, kb);
            VJ_CHECK(l.kernel_object && l.workgroup_x && l.grid_x && l.grid_x % l.workgroup_x == 0);
            const auto& lr = ranks[0].launches[i];
            const auto& pr = be->state()[0].ring[i];
            VJ_CHECK(pkt.header == pr.header && pkt.kernel_object == pr.kernel_object && pkt.setup == pr.setup);
            VJ_CHECK(pkt.workgroup_size_x == pr.workgroup_size_x && pkt.workgroup_size_y == pr.workgroup_size_y &&
                     pkt.workgroup_size_z == pr.workgroup_size_z && pkt.group_segment_size == pr.group_segment_size &&
                     pkt.private_segment_size == pr.private_segment_size && pkt.completion_signal == pr.completion_signal &&
                     l.direct_bytes == lr.direct_bytes);
            VJ_CHECK(l.system_collective == lr.system_collective && l.bar0_collective == lr.bar0_collective &&
                     l.rank_local == lr.rank_local);
            if (!l.rank_local || a.tag == vmds41::kTagAttnChain)
                VJ_CHECK(pkt.grid_size_x == pr.grid_size_x && pkt.grid_size_y == pr.grid_size_y && pkt.grid_size_z == pr.grid_size_z);
            if (l.bar0_collective) {
                VJ_CHECK(l.system_collective && l.bar0_tiles == lr.bar0_tiles && span(arena, l.bar0_va, 5120 * 4));
                VJ_CHECK(pkt.header == kfd::make_aql_header(kfd::kPacketTypeKernelDispatch, true,
                                                           kfd::kFenceScopeSystem, kfd::kFenceScopeSystem));
                uint32_t epoch = 0;
                VJ_CHECK(l.bar0_epoch_off + 4ull <= l.direct_bytes);
                std::memcpy(&epoch, l.direct_kernarg + l.bar0_epoch_off, 4);
                guard.push_back({l.kernel_object, l.bar0_va, l.bar0_tiles, epoch, l.bar0_epoch_stream, true, true, false});
                result.collectives[r].emplace_back(a.layer, pkt.header, epoch);
            }
            if (a.tag == vmds41::kTagAttnChain) {
                const auto x = args<AttnChainArgs>(l);
                VJ_CHECK(fused && x.rows == heads * 512u && x.cols == 1280u);
                VJ_CHECK(span(arena, x.w, uint64_t(x.rows) * x.cols / 2) && span(arena, x.ws, uint64_t(x.rows) * x.cols / 16));
                VJ_CHECK(span(arena, x.x, x.cols / 2) && span(arena, x.xs, x.cols / 4));
                ring[a.layer] = x.ring;
                chain_qh[a.layer] = x.qh;
                VJ_CHECK(csa[a.layer].qh == 0); // producer before consumer
            } else if (a.tag == vmds41::kTagCsaRopeRingFused) {
                VJ_CHECK(!fused);
                ring[a.layer] = args<RopeRingFusedArgs>(l);
            } else if (a.tag == vmds41::kTagCsaAttn) {
                const auto x = args<MlaLatentArgs>(l);
                const auto& w = ring[a.layer];
                VJ_CHECK(x.pos == pos && w.start_pos == pos && x.win == w.ring_dst && x.src_layer == 0 && x.n_sel == 512);
                VJ_CHECK(!fused || x.qh == chain_qh[a.layer]);
                VJ_CHECK(w.rope.pos[w.ring_task] == pos && w.rope.n == (a.layer == 0 ? (fused ? 4u : 5u) : (fused ? 1u : 2u)));
                for (uint32_t t = 0; t < w.rope.n; ++t) {
                    VJ_CHECK(span(arena, w.rope.x[t], 4ull * w.rope.rows[t] * w.rope.dim[t]));
                    VJ_CHECK(span(arena, w.rope.table[t], 32 * sizeof(float)));
                    if (fused) VJ_CHECK(disjoint(x.qh, heads * 512ull * 4, w.rope.x[t], 4ull * w.rope.rows[t] * w.rope.dim[t]));
                }
                VJ_CHECK(((x.flags & kMlaHeadsMask) >> kMlaHeadsShift) == heads);
                VJ_CHECK(((x.flags & kMlaHead0Mask) >> kMlaHead0Shift) == (r == 0 ? 0u : (r == 1 ? 22u : 43u)));
                VJ_CHECK(span(arena, x.win, kWin) && span(arena, x.qh, heads * 512ull * 4) &&
                         span(arena, x.oq, 64ull * 512 * 2) && span(arena, x.cmp, kCtx / 2 * 288u) &&
                         span(arena, x.sel, 512 * sizeof(int32_t)) && span(arena, x.sink, 64 * sizeof(float)) &&
                         span(arena, x.rope, 32 * sizeof(float)) && span(arena, x.status, sizeof(uint32_t)) &&
                         span(arena, x.os, vjmla_abi::kSplitWsBytes));
                VJ_CHECK(l.grid_x == heads * 4u * l.workgroup_x);
                VJ_CHECK(disjoint(x.win, kWin, x.cmp, kCtx / 2 * 288u) && disjoint(x.win, kWin, x.sel, 2048) &&
                         disjoint(x.cmp, kCtx / 2 * 288u, x.sel, 2048));
                csa[a.layer] = x;
            }
            const auto* raw = reinterpret_cast<const uint8_t*>(&pkt);
            image.insert(image.end(), raw, raw + sizeof(pkt));
            std::vector<uint8_t> arg_bytes(kb);
            VJ_CHECK(be->read(r, l.kernarg, arg_bytes.data(), arg_bytes.size()));
            image.insert(image.end(), arg_bytes.begin(), arg_bytes.end());
        }
        VJ_CHECK(guard.size() == kLayers && preflight_guards::check_bar0_batch_safety(guard, capture.packets).ok);
        VJ_CHECK(csa[0].win && csa[1].win && disjoint(csa[0].win, kWin, csa[1].win, kWin));
        VJ_CHECK(csa[0].cmp == csa[1].cmp && csa[0].sel == csa[1].sel);
        for (uint32_t peer = 0; peer < r; ++peer)
            VJ_CHECK(disjoint(arena.slab.va, kArena, be->arena(peer).slab.va, kArena));
    }
    VJ_CHECK(result.collectives[0] == result.collectives[1] && result.collectives[0] == result.collectives[2]);
    return result;
}
}

int main() {
    ::setenv("VJ_DS41_SHARD_ATTN_TP3", "1", 1);
    ::setenv("VJ_DS41_CSA_SPLITKV", "1", 1);
    VJ_CHECK(!kernel_runs(Kernel::Ds41Csa, vm::GemvQ4Dot8));
    VJ_CHECK(!kernel_runs(Kernel::Ds41CsaAttn, vm::GemvQ4Dot8, true));
    Fixture fixture;
    const auto base = run(fixture, nullptr);
    for (const char* off : {"0", "on"}) VJ_CHECK(run(fixture, off).image == base.image);
    const auto fused = run(fixture, "1");
    VJ_CHECK(base.dispatches == fused.dispatches + kLayers && base.collectives == fused.collectives);
    std::printf("TP3 shared KV: %zu -> %zu dispatches/rank, %u unchanged BAR0 collectives, identical unset/0 packets and args\n",
                base.dispatches, fused.dispatches, kLayers);
}
