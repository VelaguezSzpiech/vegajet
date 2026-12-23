// SPDX-License-Identifier: AGPL-3.0-only
#include "core/kfd_aql.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_lower_ds41.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <utility>

namespace {
using namespace vegajet;
using namespace vegajet::kfd;
using namespace vegajet::vmplan;

// Metadata-only 40-layer Recipe D decode fixture. No checkpoint, device or code objects are needed.
Ds41Spec fixture() {
    Ds41Spec s;
    s.cfg.n_layers = 40;
    s.cfg.norm_eps = 1e-20;
    s.hidden = 5120; s.heads = 64; s.head_dim = 512; s.rope = 64;
    s.q_lora = 1280; s.o_lora = 1024; s.o_groups = 8; s.window = 128;
    s.idx_heads = 32; s.idx_dim = 128; s.idx_topk = 512;
    s.hc = 4; s.hc_iters = 20; s.hc_eps = 1e-6f;
    s.top_k = 6; s.n_experts = 384; s.vocab = 129280;
    s.norm_topk_prob = true; s.swiglu_limit = 10.0f; s.route_scale = 1.5f;
    s.engram_cols = 8; s.engram_head_dim = 256;
    s.cand_block_size = 8; s.cand_topk_blocks = 2048; s.candidate_source = 2;
    s.cfg.kv_source_layers = {2, 10, 20, 30};
    s.cfg.index_source_layers = {2, 6, 10, 15, 20, 25, 30, 35};
    for (int id = 0; id < 40; ++id) {
        Ds41LayerSpec l;
        l.id = id;
        l.ratio = id < 2 ? 0 : id < 20 ? 2 : 16;
        l.kv_source = ::ds41::guards::contains(s.cfg.kv_source_layers, id);
        l.index_source = ::ds41::guards::contains(s.cfg.index_source_layers, id);
        l.engram = id == 1 || id == 14;
        if (l.kv_source) {
            l.t["attn_comp_kv.weight"] = {};
            l.t["attn_comp_gate.weight"] = {};
            l.t["indexer.attn_k.weight"] = {};
        }
        s.layers.push_back(l);
        s.selection_backbone.push_back(id);
    }
    auto& t = s.toggles;
    t.hc_fused = t.woa_tp3 = t.trunk_gemv = t.fuse_qkv = t.rms_quant = true;
    t.fuse_rope_ring = t.k7_moe = t.k7_fuse_q = t.k7_hc_post = t.router_fused = true;
    t.fast_head = true;
    return s;
}

struct Counts {
    std::array<size_t, 3> acquire{}, release{};
    size_t barriers = 0;
};

void count(Counts& c, uint16_t header) {
    VJ_CHECK((header & 0xffu) == kPacketTypeKernelDispatch);
    const unsigned acquire = (header >> 9u) & 3u, release = (header >> 11u) & 3u;
    VJ_CHECK(acquire < c.acquire.size() && release < c.release.size());
    ++c.acquire[acquire];
    ++c.release[release];
    c.barriers += (header >> 8u) & 1u;
}

void check_counts(const char* label, const Counts& c, const Counts& expected) {
    std::printf("%s acquire {NONE %zu, AGENT %zu, SYSTEM %zu}, release {NONE %zu, AGENT %zu, SYSTEM %zu}, barrier %zu\n",
                label, c.acquire[0], c.acquire[1], c.acquire[2], c.release[0], c.release[1], c.release[2], c.barriers);
    VJ_CHECK(c.acquire == expected.acquire && c.release == expected.release && c.barriers == expected.barriers);
}

// Mirrors KfdBackend::build_prebaked_specs for one rank: rank_local fences, optional sibling FP4 barrier overlap
// (unchanged for the tagged path, where each launch is separated by a timestamp packet), optional TAG_MRI stamps.
std::pair<Counts, Counts> count_headers(const std::vector<AqlPrebakedDispatch>& plan, bool rank_local,
                                        bool allow_overlap, bool tagged) {
    const size_t n = tagged ? 2 * plan.size() + 1 : plan.size();
    AqlPrebakedDispatch stamp{};
    stamp.rank_local = rank_local;
    std::vector<AqlPrebakedDispatch> dispatches;
    dispatches.reserve(n);
    if (tagged) dispatches.push_back(stamp);
    for (auto d : plan) {
        d.rank_local = d.rank_local && rank_local;
        if (allow_overlap && d.barrier && !dispatches.empty()) {
            size_t group = dispatches.size();
            while (group > 0 && !dispatches[group - 1].barrier) --group;
            if (group > 0) --group;
            bool disjoint = true;
            for (size_t j = group; j < dispatches.size() && disjoint; ++j)
                disjoint = vmds41::independent_fp4(dispatches[j], d);
            if (disjoint) d.barrier = 0;
        }
        dispatches.push_back(d);
        if (tagged) dispatches.push_back(stamp);
    }
    preflight_guards::AqlChunkPlan chunks;
    VJ_CHECK(preflight_guards::plan_aql_chunks(dispatches.size(), chunks).ok && chunks.chunks == 1);
    const auto headers = prebaked_dispatch_headers(dispatches.data(), dispatches.size());
    Counts model, stamps;
    size_t collectives = 0;
    for (size_t i = 0; i < headers.size(); ++i) {
        if (dispatches[i].system_collective) {
            ++collectives;
            VJ_CHECK(headers[i] == make_aql_header(kPacketTypeKernelDispatch, true, kFenceScopeSystem, kFenceScopeSystem));
            if (i + 1 < headers.size()) VJ_CHECK(headers[i + 1] & (1u << 8u));
        }
        count(tagged && i % 2 == 0 ? stamps : model, headers[i]);
    }
    VJ_CHECK(collectives == 81);
    VJ_CHECK(((headers.front() >> 9u) & 3u) == kFenceScopeSystem);
    VJ_CHECK(((headers.back() >> 11u) & 3u) == kFenceScopeSystem);
    return {model, stamps};
}

}  // namespace

int main() {
    // Include a barrier-free wave, adjacent collectives and one at the end of the chunk.
    {
        std::array<AqlPrebakedDispatch, 8> specs{};
        for (auto& spec : specs) spec.barrier = false;
        specs[2].system_collective = specs[3].system_collective = specs[7].system_collective = true;
        specs[6].barrier = true;
        const auto headers = prebaked_dispatch_headers(specs.data(), specs.size(),
                                                      /*strict_verify_fences=*/false, /*strict_agent=*/true);
        Counts actual;
        for (size_t i = 0; i < specs.size(); ++i) {
            const bool collective = specs[i].system_collective;
            const bool barrier = i == 0 || specs[i].barrier || collective || specs[i - 1].system_collective;
            VJ_CHECK(headers[i] == make_aql_header(kPacketTypeKernelDispatch, barrier,
                collective || i == 0 ? kFenceScopeSystem : kFenceScopeAgent,
                collective ? kFenceScopeSystem : kFenceScopeAgent));
            count(actual, headers[i]);
        }
        check_counts("raw strict agent dispatches", actual, {{0, 4, 4}, {0, 5, 3}, 6});
        VJ_CHECK(prebaked_completion_header() ==
                 make_aql_header(kPacketTypeBarrierAnd, true, kFenceScopeSystem, kFenceScopeSystem));
    }

    const auto plan = lower_ds41(fixture(), Ds41Recipe::DTrunkW4, 3);
    VJ_CHECK(plan.complete());
    VJ_CHECK(plan.n_layers == 40);
    VJ_CHECK(plan.launches.size() == 616);
    auto ultra_spec = fixture();
    ultra_spec.toggles.k7_fuse_q = false;  // Ultra itself selects the fused producer on eligible layers.
    ultra_spec.toggles.k7_ultra = true;
    const auto ultra_plan = lower_ds41(ultra_spec, Ds41Recipe::DTrunkW4, 3);
    VJ_CHECK(ultra_plan.complete() && ultra_plan.launches.size() == plan.launches.size());
    size_t ultra_gu = 0, ultra_down = 0;
    for (size_t i = 0; i < plan.launches.size(); ++i) {
        const auto& base = plan.launches[i];
        const auto& ultra = ultra_plan.launches[i];
        VJ_CHECK(base.tag == ultra.tag && base.ops == ultra.ops);
        VJ_CHECK(vmds41::rank_local_dispatch(base) == vmds41::rank_local_dispatch(ultra));
        VJ_CHECK(!base.attrs.count("k7_ultra"));
        if (ultra.tag == vmds41::kTagK7Gu) {
            VJ_CHECK(ultra.attrs.at("fuse_q") == 1.0 && ultra.attrs.at("k7_ultra") == 1.0);
            ++ultra_gu;
        } else if (ultra.tag == vmds41::kTagK7Down) {
            VJ_CHECK(ultra.attrs.at("k7_ultra") == 1.0 && ultra.attrs.at("k7_hc_post") == base.attrs.at("k7_hc_post"));
            ++ultra_down;
        }
    }
    VJ_CHECK(ultra_gu == 40 && ultra_down == 40);
    LoadedKernel fp4{};
    fp4.name = "vj_ds41_fp4_row";
    std::vector<vmling::Dispatch> fp4_args(plan.launches.size());
    std::vector<AqlPrebakedDispatch> specs(plan.launches.size());
    for (size_t i = 0; i < plan.launches.size(); ++i) {
        const auto& launch = plan.launches[i];
        auto& spec = specs[i];
        // The fixture uses peer BAR0 for the 80 ArTiles and the standalone fast head's tropical argmax.
        spec.system_collective = std::count(launch.ops.begin(), launch.ops.end(), vm::ArTile) != 0 ||
                                 launch.kernel == Kernel::Ds41Head;
        spec.rank_local = vmds41::rank_local_dispatch(launch);
        if (launch.tag != vmds41::kTagCsaFp4) continue;
        vmds41::Fp4RowIn in;
        in.src = 0x100000 + i * 0x20000;
        in.dst = in.src + 0x10000;
        in.src_bytes = in.dst_bytes = 0x10000;
        in.rows = static_cast<uint32_t>(launch.attrs.at("rows"));
        in.dim = static_cast<uint32_t>(launch.attrs.at("dim"));
        in.mode = static_cast<uint32_t>(launch.attrs.at("mode"));
        auto& packed = fp4_args[i];
        VJ_CHECK(vmds41::pack_fp4_row(in, &packed, nullptr, nullptr));
        spec.kernel = &fp4;
        spec.kernargs = packed.args.data();
        spec.kernarg_bytes = packed.kernarg_bytes;
    }
    const auto raw_before = count_headers(specs, /*rank_local=*/false, /*overlap=*/false, /*tagged=*/false);
    const auto raw_after = count_headers(specs, /*rank_local=*/true, /*overlap=*/true, /*tagged=*/false);
    const auto peer_tagged = count_headers(specs, /*rank_local=*/true, /*overlap=*/false, /*tagged=*/false);
    const auto tagged_before = count_headers(specs, /*rank_local=*/false, /*overlap=*/false, /*tagged=*/true);
    const auto tagged_after = count_headers(specs, /*rank_local=*/true, /*overlap=*/false, /*tagged=*/true);
    check_counts("raw model before", raw_before.first, {{0, 454, 162}, {0, 454, 162}, 616});
    check_counts("raw model after", raw_after.first, {{0, 531, 85}, {0, 534, 82}, 608});
    check_counts("tagged model before", tagged_before.first, {{0, 535, 81}, {0, 535, 81}, 616});
    check_counts("tagged model after", tagged_after.first, {{0, 535, 81}, {0, 535, 81}, 616});
    check_counts("tagged stamps before", tagged_before.second, {{0, 535, 82}, {0, 535, 82}, 617});
    check_counts("tagged stamps after", tagged_after.second, {{0, 616, 1}, {0, 616, 1}, 617});
    check_counts("tagged peers after", peer_tagged.first, {{0, 531, 85}, {0, 534, 82}, 616});

    // 518 audited rank-local launches, 81 BAR0 system collectives, 17 unaudited non-local non-collective launches.
    size_t local = 0, sysc = 0;
    for (const auto& d : specs) {
        local += d.rank_local;
        sysc += d.system_collective;
    }
    VJ_CHECK(local == 518 && sysc == 81 && specs.size() - local - sysc == 17);

    // Fence assignment unit checks: local neighbors of a collective drop SYSTEM; local barrier-free overlaps keep
    // AGENT acquire (their kernels read inputs from the prior wave with ordinary cached loads); non-local barrier-free
    // packets use acquire NONE.
    {
        uint8_t b[8], sc[8] = {}, loc[8] = {};
        for (int i = 0; i < 8; ++i) b[i] = 1;
        sc[4] = 1;
        loc[3] = loc[5] = loc[6] = 1;
        b[6] = 0;  // barrier-free packet after the collective's forced successor
        uint16_t acq[8] = {}, rel[8] = {};
        assign_aql_batch_fences(8, b, sc, false, acq, rel, loc);
        VJ_CHECK(b[4] == 1 && b[5] == 1 && b[6] == 0);  // collective forces its own and the next barrier bit
        VJ_CHECK(acq[3] == kFenceScopeAgent && rel[3] == kFenceScopeAgent);
        VJ_CHECK(acq[4] == kFenceScopeSystem && rel[4] == kFenceScopeSystem);
        VJ_CHECK(acq[5] == kFenceScopeAgent && acq[6] == kFenceScopeAgent);
        uint16_t acq2[8] = {}, rel2[8] = {};
        assign_aql_batch_fences(8, b, sc, false, acq2, rel2);
        VJ_CHECK(acq2[6] == kFenceScopeNone);
    }

    // Sharing an input is allowed. Aliasing a write with either operand of the other launch is unsafe.
    std::array<uint8_t, 32> aliases{};
    const auto first = std::find_if(specs.begin(), specs.end(), [](const auto& d) { return d.kernel; });
    VJ_CHECK(first != specs.end());
    auto other = *first;
    std::memcpy(aliases.data(), other.kernargs, aliases.size());
    other.kernargs = aliases.data();
    VJ_CHECK(!vmds41::independent_fp4(*first, other));  // WAW
    const uint64_t separate = 0x60000000;
    std::memcpy(aliases.data() + 8, &separate, sizeof separate);
    VJ_CHECK(vmds41::independent_fp4(*first, other));
    std::memcpy(aliases.data(), static_cast<const uint8_t*>(first->kernargs) + 8, sizeof separate);
    VJ_CHECK(!vmds41::independent_fp4(*first, other));  // RAW
    VJ_CHECK(!vmds41::independent_fp4(other, *first));  // WAR
    return 0;
}
