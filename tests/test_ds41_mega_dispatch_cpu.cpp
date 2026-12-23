// SPDX-License-Identifier: AGPL-3.0-only
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "core/ds41_verify_trunk_mega.hpp"
#include "core/ds41_fitq_prefill_v2.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include "core/vm_layer_program.hpp"
#include <cassert>
#include <cstdio>
#include <type_traits>
using namespace vegajet;
using namespace vegajet::vmengine;
using Packet = BatchDispatch;
using Patch = Ds41VerifyTemplateCache::Patch;
using Packets = std::vector<std::vector<Packet>>;
using Patches = std::vector<std::vector<Patch>>;
namespace sp = vjds41split;
namespace hot = ds41hot;

struct Rank {
    std::map<std::string, uint64_t> ds41_verify_k;
    uint64_t ds41_verify_trunk_mega_sync = 0;
    std::vector<std::pair<uint64_t, uint64_t>> seq_regions;
};

template <class A> Packet pack(uint64_t ko, unsigned wg, unsigned groups, unsigned y, const A& args) {
    Packet d;
    d.kernel_object = ko;
    d.wg_x = wg;
    d.grid_x = wg * groups;
    d.grid_y = y;
    d.kernarg_bytes = sizeof args;
    std::memcpy(d.kernarg, &args, sizeof args);
    return d;
}
template <class A> A unpack(const Packet& d) {
    assert(d.kernarg_bytes == sizeof(A));
    A a{};
    std::memcpy(&a, d.kernarg, sizeof a);
    return a;
}
static bool init(Rank& rank, unsigned r, unsigned fail, std::string& reason) {
    return vjtm::setup(
        rank, r,
        [&](const char* name, uint64_t* ko, std::string* err) {
            *ko = (!std::strcmp(name, vjtm::kPreSymbol) ? 100 : 200) + r;
            if (fail == 1) {
                *err = "missing KO";
                return false;
            }
            return true;
        },
        [&](size_t n) -> uint64_t {
            assert(n == 64);
            return fail == 2 ? 0 : 0x10000 + r * 64;
        },
        [&](uint64_t va, const uint32_t* p, size_t n, std::string* err) {
            assert(va && n == 64);
            for (size_t j = 0; j < n / 4; ++j)
                assert(!p[j]);
            if (fail == 3) {
                *err = "injected";
                return false;
            }
            return true;
        },
        reason);
}
static constexpr uint64_t base = 0x10000000;
static uint64_t va(unsigned i) {
    return base + uint64_t(i) * 0x100000;
}

#ifdef VJ_REAL_EMITTER
static void real_emit(std::vector<Packet>& d, Rank& rank, unsigned m, unsigned r) {
    RankState s{};
    s.values = base;
    s.values_bytes = 0x2000000;
    s.batch_values = 0x40000000;
    s.batch_M = m;
    s.ds41_verify_split_scratch = va(28);
    s.ds41_verify_arrivals = va(27);
    s.ds41_verify_k = rank.ds41_verify_k;
    s.ds41_verify_k["vj_ds41_verify_hc_pre"] = 87;
    for (auto name : {vjpmc::pre6_v2, vjflat::pre6, vjmacro::moe_pre6, vjmacro::moe_pre12})
        s.ds41_verify_k[name] = rank.ds41_verify_k.at(name);
    s.ds41_verify_dense = vmds41::verify_dense_from_env();
    vmplan::TokenPlan plan;
    plan.launches.resize(4);
    s.standalone.resize(4);
    s.ds41_verify_layout.launches.resize(4);
    s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>(4);
    auto add = [&](unsigned i, const char* tag, const char* symbol, size_t n, unsigned groups) {
        plan.launches[i].tag = tag;
        auto& sd = s.standalone[i];
        sd.launch = i;
        sd.symbol = symbol;
        sd.kernel_object = 777;
        sd.grid_x = 256 * groups;
        sd.wg_x = 256;
        sd.kernarg_bytes = n;
        sd.bar0_epoch_off = UINT32_MAX;
        s.standalone_args->at(i).resize(n);
    };
    auto put = [&](unsigned i, unsigned off, auto v) {
        std::memcpy(s.standalone_args->at(i).data() + off, &v, sizeof v);
    };
    auto span = [&](unsigned i, unsigned off, unsigned id, unsigned pitch) {
        put(i, off, va(id));
        s.ds41_verify_layout.launches[i].push_back({va(id), pitch, va(id) - base});
    };
    add(0, vmds41::kTagHcPreFused, "vj_ds41_hc_pre_fused", 144, 25);
    span(0, 0, 1, 81920);
    put(0, 8, va(2));
    put(0, 16, va(3));
    put(0, 24, va(4));
    span(0, 32, 5, 16);
    span(0, 48, 6, 16);
    span(0, 56, 7, 16);
    span(0, 64, 8, 64);
    span(0, 88, 9, 5120);
    span(0, 96, 10, 640);
    put(0, 120, 1u);
    put(0, 124, 5120u);
    put(0, 128, 20u);
    put(0, 132, 4u);
    put(0, 136, 1e-6f);
    put(0, 140, 1e-20f);
    add(1, vmds41::kTagTrunkGemvDual, "vj_ds41_trunk_gemv_dual", 96, 1);
    for (unsigned j = 0; j < 4; ++j)
        put(1, j * 8, va(11 + j));
    span(1, 32, 9, 5120);
    span(1, 40, 10, 640);
    span(1, 48, 15, 5120);
    span(1, 56, 16, 2048);
    put(1, 64, 1280u);
    put(1, 68, 512u);
    put(1, 72, 5120u);
    put(1, 84, 2u);
    add(2, vmds41::kTagRmsQuantPair, "vj_ds41_rms_quant_pair", 128, 2);
    span(2, 0, 15, 5120);
    put(2, 8, va(17));
    span(2, 16, 18, 5120);
    span(2, 24, 19, 640);
    span(2, 32, 20, 320);
    put(2, 40, 1280u);
    put(2, 48, 1e-20f);
    span(2, 64, 16, 2048);
    put(2, 72, va(21));
    span(2, 80, 22, 2048);
    put(2, 104, 512u);
    put(2, 108, 2u);
    put(2, 112, 1e-20f);
    assert(vmds41::verify_micro_batch_on());
    if (!vmds41::verify_pmc_kill_on()) assert(!vmds41::verify_sol_v2_on());
    assert(hot::ds41_stateless_verify_step(plan, s, 0, 0, m, d[0], true, false));
    assert(hot::ds41_stateless_verify_step(plan, s, 2, 2, m, d[2], true, false));
    std::vector<vmling::VerifyStep> out;
    std::string err;
    auto sw = hot::ds41_dense_switches(m);
    sw.pair_stream = true;
    sw.dense_v6 = true;
    assert(hot::ds41_dense_trunk_steps(plan, s, 1, 1, m, &out, &err, false, sw));
    assert(out.size() == 1 && out[0].args.size() == sizeof(vjtm::Post));
    d[1].kernel_object = out[0].kernel_object;
    d[1].wg_x = out[0].wg_x;
    d[1].grid_x = out[0].grid_x;
    d[1].kernarg_bytes = out[0].args.size();
    std::memcpy(d[1].kernarg, out[0].args.data(), out[0].args.size());
    add(3, vmds41::kTagTrunkGemv, "vj_ds41_trunk_gemv_b", 64, 1);
    put(3, 0, va(11));
    put(3, 8, va(12));
    const unsigned cols = r == 1 ? (vmds41::verify_pmc_kill_on() ? 2048 : 4096) : 3072;
    span(3, 16, 23, cols * 4);
    s.ds41_verify_v3_scratch = va(32);
    s.ds41_verify_v3_scratch_bytes = 2 * vjsol::quant_bytes;
    span(3, 32, 25, 20480);
    put(3, 40, 5120u);
    put(3, 44, cols);
    put(3, 52, 1u);
    put(3, 48, 0u);
    out.clear();
    assert(hot::ds41_dense_trunk_steps(plan, s, 3, 3, m, &out, &err, false, sw));
    assert(out.size() == 2 && out[0].args.size() == sizeof(vjsol::Quant) && out[1].args.size() == sizeof(vjtm::Post));
    for (const auto& step : out) {
        auto& p = d.emplace_back();
        p.kernel_object = step.kernel_object;
        p.wg_x = step.wg_x;
        p.grid_x = step.grid_x;
        p.grid_y = step.grid_y;
        p.kernarg_bytes = step.args.size();
        std::memcpy(p.kernarg, step.args.data(), step.args.size());
    }
    // Feed the real split boundary promoter (including peer rebasing).
    vjds41spec::HcBoundaryArgs h{};
    h.partial = va(25); h.ar_post = va(7); h.ar_comb = va(8); h.hc = va(1);
    h.hc_fn = va(2); h.hc_scale = va(3); h.hc_base = va(4); h.pre_in = va(5);
    h.pre_out = va(6); h.post_out = va(9); h.comb_out = va(10);
    h.dim = 5120; h.tile_rows = 256; h.me = r; h.nranks = 3; h.iters = 20;
    s.io = va(33); h.status = s.io + offsetof(IoBlock, status);
    s.ds41_verify_k[sp::kMixKernel] = 90;
    s.ds41_verify_k[sp::kCollapseKernel] = 91;
    s.ds41_verify_k[vmds41::verify_pmc_kill_on() ? vjpmc::hc(m) : m > 6 ? vjburst::hc : vjsol::hc] = 92;
    std::vector<RankState> peers(3);
    for (unsigned j = 0; j < 3; ++j) {
        h.peer_rx[j] = va(40 + j);
        h.peer_flag[j] = va(43 + j);
    }
    s.rx = h.rx = h.peer_rx[r]; s.flag = h.flag = h.peer_flag[r];
    add(3, vmds41::kTagHcBoundaryFused, "vj_ds41_hc_boundary_mega", sizeof h, 49);
    s.standalone[3].bar0_epoch_off = offsetof(vjds41spec::HcBoundaryArgs, epoch);
    put(3, 0, h);
    for (auto [id, pitch] : {std::pair<unsigned, unsigned>{1,81920}, {5,16}, {6,16}, {7,16}, {8,64}, {9,16}, {10,64}})
        s.ds41_verify_layout.launches[3].push_back({va(id), pitch, va(id) - base});
    peers[r] = std::move(s);
    for (unsigned j = 0; j < 3; ++j) {
        peers[j].rx = h.peer_rx[j]; peers[j].flag = h.peer_flag[j];
        peers[j].ds41_verify_boundary_rx = va(46 + j);
        peers[j].ds41_verify_k = peers[r].ds41_verify_k;
        peers[j].ds41_verify_arrivals = va(27);
    }
    std::array<Packet, 2> tail{};
    assert(hot::ds41_verify_batch_boundary_step(plan, peers, r, 3, 3, m, d.emplace_back(), &tail));
    assert(d.back().kernel_object == 5 && d.back().bar0_collective);
}
#endif

static void run(unsigned m, bool pmc) {
    std::vector<Rank> ranks(3);
    Packets ds(3);
    Patches patches(3);
    std::vector<std::vector<uint32_t>> cuts(3, {4, 6, UINT32_MAX});
    for (unsigned r = 0; r < 3; ++r) {
        std::string why;
        assert(init(ranks[r], r, 0, why));
        auto& k = ranks[r].ds41_verify_k;
        auto dense = [&](unsigned fmt) { return m > 6 ? vjburst::dense[fmt] : vjsol::dense[m > 4][fmt]; };
        k[pmc ? vjpmc::pre(m) : m > 6 ? vjburst::pre : vjsol::pre] = 1;
        k[dense(2)] = 2;
        k[vjmicro::kRmsSymbol] = 3;
        k[dense(0)] = 4;
        k[sp::kArV5Kernel] = 5;
        k[vjsol::prep] = 6;
        k[vjpmc::pre6_v2] = 7;
        k[vjflat::pre6] = 8;
        k[vjmacro::moe_pre6] = 9;
        k[vjmacro::moe_pre12] = 10;
        sp::CombinedArgs h{};
        auto& a = h.hc;
        a.hc = va(1);
        a.hc_fn = va(2);
        a.hc_scale = va(3);
        a.hc_base = va(4);
        a.pre_in = va(5);
        a.pre = va(6);
        a.post = va(7);
        a.comb = va(8);
        a.yq8 = va(9);
        a.yq8s = va(10);
        a.scratch = va(28);
        a.hc_eps = 1e-6f;
        a.norm_eps = 1e-20f;
        a.M = m;
        a.flags = 4;
        h.arrivals = va(27);
        vjtm::Post x{va(11), va(12), va(13), va(14), va(9), va(10), va(15), va(16), 1280,
                     512,    5120,   2,      0,      m,     5120,   640,    5120,   2048};
        vjmicro::Args rms{};
        rms.rows[0] = {{va(15), va(17), va(18), va(19), va(20), 1280, 0, 1e-20f, 0, 0}, 5120, 5120, 640, 320};
        rms.rows[1] = {{va(16), va(21), va(22), 0, 0, 512, 2, 1e-20f, 0, 0}, 2048, 2048, 0, 0};
        ds[r] = {pack(1, 256, pmc ? (m > 6 ? 13 : 10) : 25, pmc && m <= 6 ? sp::pmc_grid_y(m) : m, h),
                 pack(2, 192, vjsol::grid(x), 1, x), pack(3, 256, 8, m, rms)};
#ifdef VJ_REAL_EMITTER
        real_emit(ds[r], ranks[r], m, r);
#endif
        sp::CombinedArgs check{};
        assert(vjtm::match_hc_pre(ds[r][0], ranks[r], m, check));
        auto bad = ds[r][0];
        bad.grid_x += 256;
        assert(!vjtm::match_hc_pre(bad, ranks[r], m, check));
        if (m <= 6 || m == 12) {
            assert(vjtm::match_hc_pre(pack(m == 12 ? 10 : 9, 256, 26, m, h), ranks[r], m, check));
        }
#ifndef VJ_REAL_EMITTER
        vjtm::Post w{va(60), va(70), 0, 0, va(9), 0, va(15), 0, 5120, 0, 2048, 0, 0, m, 8192, 0, 20480, 0};
        auto quant = vjsol::prepare(w, va(32));
        ds[r].push_back(pack(6, 32, 8, m, quant));
        ds[r].push_back(pack(4, 192, vjsol::grid(w), 1, w));
        sp::ArArgs ar{};
        ar.partial = w.y_a;
        ar.M = m;
        ar.me = r;
        ar.epoch = 42;
        ar.status = va(17);
        ar.hc = va(1);
        ar.post = va(7);
        ar.comb = va(8);
        ar.scratch = va(28);
        for (unsigned j = 0; j < 3; ++j) {
            ar.peer_rx[j] = va(18 + j);
            ar.peer_flag[j] = va(21 + j);
        }
        ar.rx = ar.peer_rx[r];
        ar.flag = ar.peer_flag[r];
        auto p = pack(5, 256, 40, 1, ar);
        p.bar0_tiles = 40;
        p.system_collective = p.bar0_collective = 1;
        p.bar0_epoch = 42;
        p.bar0_va = ar.partial;
        ds[r].push_back(p);
#endif
        Patch ep{};
        ep.kind = Patch::Bar0;
        ep.packet = 5;
        ep.offset = 120;
        ep.mirror_epoch = true;
        patches[r].push_back(ep);
#ifdef VJ_REAL_EMITTER
        RankState state{};
        state.epoch = 41;
        hot::ds41_apply_patch(ep, ds[r], 0, vmplan::TokenPlan{}, state, m, 0, nullptr);
#endif
    }
    for (unsigned r = 0; r < 3; ++r) assert(vjtm::cache_epochs(ds[r], 0, ranks[r], patches[r]));
    auto reject = [&](Packets bad, Patches mirrors) {
        assert(!vjtm::select_post(bad, ranks, mirrors, cuts, m));
        for (auto& row : bad) assert(row.size() == 6);
    };
    // Preserve local/table agreement and mutate each alias independently.
    auto reject_ar = [&](auto mutate) {
        auto copy = ds;
        for (auto& row : copy) {
            auto ar = unpack<sp::ArArgs>(row[5]);
            mutate(ar, unpack<vjtm::Post>(row[4]));
            std::memcpy(row[5].kernarg, &ar, sizeof ar);
        }
        reject(std::move(copy), patches);
    };
    reject_ar([](auto& ar, const auto& d) { ar.scratch = d.x; }); // scratch_X
    reject_ar([](auto& ar, const auto&) { // flags_RX
        for (unsigned j = 0; j < 3; ++j) ar.peer_flag[j] = ar.peer_rx[j];
        ar.flag = ar.rx;
    });
    reject_ar([](auto& ar, const auto&) { ar.status = ar.partial; }); // status_partial
    reject_ar([](auto& ar, const auto&) {
        ar.peer_flag[2] = ar.peer_rx[0] - 4; // different peers, overlapping tails
        ar.flag = ar.peer_flag[ar.me];
    });
    reject_ar([](auto& ar, const auto& d) { ar.status = d.ws_a + 4; });
    reject_ar([](auto& ar, const auto&) { ar.status = ar.scratch + 4; });
    {
        auto copy = ds;
        auto rk = ranks;
        auto mirrors = patches;
        auto boundaries = cuts;
        for (unsigned r = 0; r < 3; ++r)
            rk[r].ds41_verify_trunk_mega_sync = unpack<vjtm::Post>(copy[r][1]).x; // counter_X
        assert(!vjtm::fold_pre(copy, rk, mirrors, boundaries, m));
        for (const auto& row : copy) assert(row.size() == 6);
    }
    auto bad = ds;
    bad[2][5].bar0_va = 0;
    reject(bad, patches);
    for (unsigned fault = 0; fault < 3; ++fault) {
        bad = ds;
        auto wob = unpack<vjtm::Post>(bad[1][4]);
        if (!fault) wob.format = vjdensev3::kQ8;
        else if (fault == 1) wob.xs_tok_bytes = 4;
        else wob.x = va(51);
        bad[1][4] = pack(4, 192, vjsol::grid(wob), 1, wob);
        reject(bad, patches);
    }
    bad = ds;
    auto ar = unpack<sp::ArArgs>(bad[2][5]);
    ar.peer_flag[1] = va(52);
    std::memcpy(bad[2][5].kernarg, &ar, sizeof ar);
    reject(bad, patches);
    auto bad_patch = patches;
    bad_patch[0][0].offset = 0;
    reject(ds, bad_patch);
    bad_patch[0].clear();
    assert(!vjtm::cache_epochs(ds[0], 0, ranks[0], bad_patch[0]));
    reject(ds, bad_patch);
    bad_patch[0].assign(2, patches[0][0]);
    assert(!vjtm::cache_epochs(ds[0], 0, ranks[0], bad_patch[0]));
    reject(ds, bad_patch);
    {
        Patches uncached(3);
        auto two = ds;
        auto boundaries = cuts;
        for (unsigned r = 0; r < 3; ++r) two[r].insert(two[r].end(), ds[r].begin(), ds[r].end());
        assert(vjtm::select_post(two, ranks, uncached, boundaries, m, false) == 2);
        for (unsigned r = 0; r < 3; ++r)
            assert(two[r].size() == 10 && two[r][9].kernel_object == 200 + r && boundaries[r][1] == 5);
    }
    cuts[0].push_back(5);
    reject(ds, patches);
    cuts[0].pop_back();
    assert(vjtm::select_post(ds, ranks, patches, cuts, m) == 1);
    for (unsigned r = 0; r < 3; ++r) {
        const auto& p = ds[r][4];
        assert(ds[r].size() == 5 && p.kernel_object == 200 + r && p.system_collective && p.bar0_collective);
        assert(p.grid_x == 40 * 1024 && p.wg_x == 1024 && patches[r][0].packet == 4);
        assert(unpack<vjwar6::Args>(p).d.y_a == p.bar0_va);
        assert(vjtm::cache_epochs(ds[r], 0, ranks[r], patches[r]));
        auto corrupt = ds[r];
        auto fused = unpack<vjwar6::Args>(p);
        // Replay the device's width guard, not merely the host selector.
        const unsigned cap = m <= vjwar6::narrow::kMaxM ? vjwar6::narrow::kMaxM : vjwar6::kMaxM;
        assert(fused.ar.M == m && vjwar6::supported(fused, cap));
        if (m <= 6) assert(!vjwar6::supported(fused, 12)); // old wide-only guard
        for (unsigned cols : {0u, 1024u, 2560u, 5120u}) {
            fused.d.cols = cols;
            std::memcpy(corrupt[4].kernarg, &fused, sizeof fused);
            assert(!vjtm::cache_epochs(corrupt, 0, ranks[r], patches[r]));
        }
    }
    if (vjtm::no_pre()) {
        // POST_ONLY retains the original HC/dense/RMS packets and their patches.
        for (unsigned r = 0; r < 3; ++r) assert(ds[r][1].kernel_object != 100 + r);
        return;
    }
    auto fold = [&] { return vjtm::fold_pre(ds, ranks, patches, cuts, m); };
    for (unsigned r = 0; r < 3; ++r) {
        auto save = ds[r][1];
        auto x = unpack<vjtm::Post>(save);
        x.x_tok_bytes += 65536;
        ds[r][1] = pack(2, 192, vjsol::grid(x), 1, x);
        assert(!fold());
        ds[r][1] = save;
        cuts[r].push_back(2);
        assert(!fold());
        cuts[r].pop_back();
        Patch cp{};
        cp.kind = Patch::Coprune;
        cp.packet = 3;
        cp.down_packet = 1;
        patches[r].push_back(cp);
        assert(!fold());
        patches[r].pop_back();
        auto q = unpack<vjmicro::Args>(ds[r][2]);
        auto rs = ds[r][2];
        q.rows[0].base.sc = x.ws_b + 4;
        ds[r][2] = pack(3, 256, 8, m, q);
        assert(!fold());
        q.rows[0].base.sc = q.rows[0].base.q + 4;
        ds[r][2] = pack(3, 256, 8, m, q);
        assert(!fold());
        q = unpack<vjmicro::Args>(rs);
        q.rows[0].sc = 0;
        ds[r][2] = pack(3, 256, 8, m, q);
        assert(!fold());
        ds[r][2] = rs;
    }
    auto other = ds;
    assert(fold() == 1);
    const auto cache = ds;
    for (unsigned r = 0; r < 3; ++r) {
        assert(ds[r].size() == 4 && ds[r][1].kernel_object == 100 + r && ds[r][3].kernel_object == 200 + r);
        assert(ds[r][3].bar0_epoch == 42 && patches[r][0].packet == 3 && cuts[r][0] == 3 && cuts[r][1] == 4 &&
               cuts[r][2] == UINT32_MAX);
        assert(unpack<vjtm::Pre>(ds[r][1]).counter == 0x10000 + r * 64);
#ifdef VJ_REAL_EMITTER
        RankState replay{};
        replay.epoch = 42;
        for (unsigned epoch : {43u, 44u}) {
            hot::ds41_apply_patch(patches[r][0], ds[r], 0, vmplan::TokenPlan{}, replay, m, 0, nullptr);
            assert(ds[r][3].bar0_epoch == epoch && unpack<vjwar6::Args>(ds[r][3]).ar.epoch == epoch);
        }
#endif
        auto x = unpack<vjtm::Post>(other[r][1]);
        x.w_a = va(30);
        other[r][1] = pack(2, 192, vjsol::grid(x), 1, x);
    }
    ds = other;
    for (unsigned r = 0; r < 3; ++r) ds[r].insert(ds[r].end(), other[r].begin(), other[r].end());
    patches.assign(3, {});
    cuts.assign(3, {});
    assert(fold() == 2);
    assert(unpack<vjtm::Pre>(ds[0][1]).dense.w_a == va(30));
    assert(unpack<vjtm::Pre>(ds[0][5]).dense.w_a == va(30));
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned f = 1; f <= 3; ++f) {
            Rank b;
            std::string err;
            assert(!init(b, r, f, err));
            assert(b.seq_regions.empty() && b.ds41_verify_k.empty());
            assert(err.find("rank=" + std::to_string(r)) != std::string::npos);
            if (f == 3) assert(err.find("injected") != std::string::npos);
        }
    ds = cache;
    assert(unpack<vjtm::Pre>(ds[0][1]).dense.w_a == va(11));
}
static void fitq() {
    using namespace fitq_prefill_v2;
    for (unsigned n : {1u, 32u, 64u, 65u, 128u, 129u, 255u, 256u}) {
        for (unsigned t = 0; t < 256; ++t) {
            unsigned own = t < n ? (t << 8) | (1u << (t % 6)) : 0;
            assert(first_slot(own) == (t < n ? t % 6 : 6u));
        }
        for (unsigned chunk : {0u, 12u, 32u, 64u, 128u}) {
            InputsV2 a{va(1), va(2), va(3), va(4), va(5), va(6), n, 224, 28, 32};
            LayoutV2 l(va(9), n, chunk);
            unsigned rows = 0;
            assert(run_moe(a, l, va(10), va(11), va(12), va(13), va(14),
                           [&](const char*, unsigned, unsigned, unsigned, const auto& args) {
                               if constexpr (std::is_same_v<std::decay_t<decltype(args)>, GroupArgsV2>) {
                                   assert(args.ids == a.ids + rows * 28 && args.weights == a.wt + rows * 32);
                                   assert(args.m && args.m <= l.stage_rows);
                                   rows += args.m;
                               }
                               return true;
                           }));
            assert(rows == n);
        }
    }
}
int main() {
    unsetenv("VJ_DS41_VERIFY_TRUNK_SOL");
    unsetenv("VJ_DS41_VERIFY_SOL_V2");
    unsetenv("VJ_DS41_FAST_VERIFY");
    unsetenv("VJ_DS41_VERIFY_AR_V5");
    unsetenv("VJ_DS41_VERIFY_TRUNK_MEGA");
    unsetenv("VJ_DS41_VERIFY_TRUNK_MEGA_NO_PRE");
    constexpr auto post_only = "VJ_DS41_VERIFY_TRUNK_MEGA_POST_ONLY";
    setenv(post_only, "true", 1);
    assert(!vjtm::enabled() && !vjtm::no_pre());
    unsetenv("VJ_DS41_VERIFY_PMC_KILL");
    unsetenv("VJ_DS41_VERIFY_M2_ULTRA");
    unsetenv("VJ_DS41_VERIFY_LEAN_M2");
    unsetenv("VJ_DS41_VERIFY_MOE_PREP_FUSE");
    unsetenv("VJ_DS41_VERIFY_MACRO_FUSED");
    unsetenv("VJ_DS41_VERIFY_FLAT_FUSE");
    vmplan::TokenPlan plan{};
    RankState rank{};
    const auto key = [&] {
        return hot::ds41_template_key(plan, rank, 12, 0, 1, false, false, false, false, false, false,
                                      false, false, false, false, false, false, false);
    };
    setenv(post_only, "1", 1);
    assert(vjtm::enabled() && vjtm::no_pre() && vmds41::verify_v5_sources_on());
    const auto post = key();
    assert(post.trunk_mega && post.trunk_mega_no_pre);
    for (unsigned m = 2; m <= 12; ++m) run(m, false);
    unsetenv(post_only);
    setenv("VJ_DS41_VERIFY_TRUNK_MEGA", "1", 1);
    assert(vjtm::enabled() && !vjtm::no_pre() && !(post == key()));
    setenv("VJ_DS41_VERIFY_TRUNK_MEGA_NO_PRE", "1", 1);
    assert(post == key());
    unsetenv("VJ_DS41_VERIFY_TRUNK_MEGA_NO_PRE");
    for (bool pmc : {false, true}) {
        setenv("VJ_DS41_VERIFY_PMC_KILL", pmc ? "1" : "0", 1);
        for (unsigned m = 2; m <= 12; ++m)
            run(m, pmc);
    }
#ifdef VJ_REAL_EMITTER
    for (auto option : {"VJ_DS41_VERIFY_MOE_PREP_FUSE", "VJ_DS41_VERIFY_MACRO_FUSED", "VJ_DS41_VERIFY_FLAT_FUSE"}) {
        setenv(option, "1", 1);
        for (unsigned m = 2; m <= 12; ++m)
            run(m, true);
        unsetenv(option);
    }
#endif
    fitq();
    std::puts("PASS: TP3 M=2..12, replay, failures, FITQ tails");
}
