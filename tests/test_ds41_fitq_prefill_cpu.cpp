// SPDX-License-Identifier: AGPL-3.0-only
// Pack-free signed FITQ trunk: real prompt scheduler, route packing and TP3 expansion.
// This backend checks packets and row order, not device arithmetic (test_ds41_fitq_verify_cpu).
#include "core/dfly2_drafter.hpp"
#include "core/ds41_fitq_prefill_v2.hpp"
#include <type_traits>
#include "core/ds41_dump_hidden.hpp"
#include "core/vjpack_manifest.hpp"
#include "core/vm_engine.hpp"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

namespace vegajet::vmengine {
namespace {
namespace mf = vjpack::manifest;
constexpr uint64_t V = 0x100000, B = 0x200000, P = 0x300000;
constexpr uint64_t groups = 100, bridge = 101, routed = 102, inverse = 103, gu = 104, combine = 105, ar = 106,
                   w4_pack = 107, w4_act = 108;
struct Capture final : MockBackend {
    Capture() : MockBackend(3, 1ull << 26, [](const auto&) { return 0; }) {}
    bool computes() const override { return true; }
    uint32_t pos[3]{}, scalar_pos[3]{}, scalar = 0, heads = 0;
    uint64_t hidden[3]{};
    float inputs[3][48]{};
    std::vector<uint32_t> widths;
    const std::vector<int32_t>* prompt = nullptr;
    bool upload(uint32_t t, uint64_t va, const void* src, size_t n, std::string*) override {
        if ((va == V && n == 16) || va == B) {
            CHECK(n <= sizeof inputs[t]);
            std::memcpy(inputs[t], src, n);
        }
        if (va == P + 24) { CHECK(n == 4); std::memcpy(&scalar_pos[t], src, n); }
        return true;
    }
    // A synthetic hidden row holds the committed position. Check the real
    // capture source (last batch row) and restore destination (scalar HC).
    bool upload_many_same(const SharedUpload* dst, size_t count, const void* src, size_t n, std::string* why) override {
        if (count != 3 || dst[0].va != V) return Backend::upload_many_same(dst, count, src, n, why);
        CHECK(n == 16);
        for (unsigned t = 0; t < 3; ++t) {
            CHECK(dst[t].rank == t && dst[t].va == V);
            std::memcpy(&pos[t], src, 4);
            hidden[t] = V;
        }
        return true;
    }
    bool download(uint32_t t, void* dst, uint64_t va, size_t n, std::string*) override {
        if (va != P + 512) {
            CHECK(va == hidden[t] && n == 16);
            std::memset(dst, 0, n);
            std::memcpy(dst, &pos[t], 4);
            return true;
        }
        CHECK(n == sizeof(IoBlock));
        IoBlock io{};
        io.next = 42;
        std::memcpy(dst, &io, n);
        return true;
    }
    bool wait(uint32_t, std::string*) override { return true; }
    void row(uint32_t t, uint32_t p, uint32_t i) {
        CHECK(p == pos[t]++ && p < prompt->size() && inputs[t][4*i] == float((*prompt)[p]));
    }
    bool submit_token(uint32_t t, const std::vector<kfd::TokenLaunch>& ls,
                      const std::vector<uint8_t>&, std::string*) override {
        CHECK(ls.size() == 10 || ls.size() == 11);
        if (!t) { ++scalar; heads += ls.size() == 11; }
        row(t, scalar_pos[t], 0);
        hidden[t] = V;
        return true;
    }
    bool submit_batch_dispatches(uint32_t t, const std::vector<BatchDispatch>& ds, std::string*) override {
        unsigned m = 0;
        while (m < ds.size() && ds[m].kernel_object == 10) {
            uint32_t p;
            CHECK(ds[m].kernarg_bytes == 36);
            std::memcpy(&p, ds[m].kernarg + 24, sizeof p);
            row(t, p, m++);
        }
        CHECK(m && m <= 12);
        hidden[t] = B + 16 * (m-1);
        if (!t) widths.push_back(m);
        if (m == 1) { CHECK(ds.size() == 10); return true; }
        const uint64_t expected[] = {groups, bridge, routed, routed, inverse, bridge, routed, inverse, w4_pack, gu, w4_act, combine, ar};
        CHECK(ds.size() == m + std::size(expected));
        for (unsigned j = 0; j < std::size(expected); ++j) CHECK(ds[m+j].kernel_object == expected[j]);
        fitq_verify::Prep prep{};
        CHECK(ds[m].kernarg_bytes == sizeof prep);
        std::memcpy(&prep, ds[m].kernarg, sizeof prep);
        CHECK(prep.m == m && prep.ids == B + 21000 * 12 && prep.groups && ds.back().bar0_epoch);
        return true;
    }
};
} // namespace

struct Ds41PrefillSafetyTest {
    static void run(const std::vector<int32_t>& ids, bool enabled, unsigned cap, bool missing = false) {
        ::setenv("VJ_DS41_PROMPT_SEED_BATCH", enabled ? "1" : "0", 1);
        ::setenv("VJ_DS41_FITQ_VERIFY_BATCH", "1", 1);
        ::setenv("VJ_DS41_FAST_PREFILL", "0", 1);
        VmEngine e;
        auto be = std::make_shared<Capture>();
        be->prompt = &ids;
        e.be_ = be;
        e.opt_.ctx = 32768;
        char tmp[] = "fitq-seed-XXXXXX";
        e.emb_fd_ = ::mkstemp(tmp);
        CHECK(e.emb_fd_ >= 0);
        ::unlink(tmp);
        std::vector<float> emb(prefix12g::kAssistant + 1);
        for (unsigned i = 0; i < emb.size(); ++i) emb[i] = float(i);
        CHECK(::write(e.emb_fd_, emb.data(), emb.size()*4) == ssize_t(emb.size()*4));
        e.emb_cols_ = 1; e.emb_rows_ = emb.size(); e.emb_rb_ = 4; e.emb_type_ = 0; e.plan_hc_ = 4;
        e.plan_.n_layers = 40;
        Replica r;
        r.ranks = {0,1,2}; r.st.resize(3);
        for (unsigned t = 0; t < 3; ++t) {
            auto& s = r.st[t];
            s.batch_eligible = s.ds41_verify = s.hy4_hybrid = true;
            s.batch_M = 12; s.hybrid_verify_rows = t == 1 ? cap : 12;
            s.io = P + 512; s.fb_bar_va = P + 1024;
            s.values = s.hc_va = V; s.values_bytes = 65536; s.batch_values = B;
            s.body_op_end = {10}; s.prog_host.resize(11);
            s.ds41_verify_layout.bytes_per_token = 65536;
            s.ds41_verify_layout.external = {{V,16,0}};
            s.ds41_verify_layout.launches.resize(11);
            s.ds41_verify_v3_scratch = 0x80000000;
            s.ds41_verify_v3_scratch_bytes = 12*5120*4;
            s.ds41_verify_boundary_rx = 0x4000000 + t*0x100000;
            s.ds41_verify_k = {{"vj_ds41_fitq_act_bridge", bridge}, {"vj_ds41_fitq_t3_verify_m", routed},
                {"vj_ds41_fitq_inverse_hdr", inverse}, {"vj_ds41_fitq_w4_pack", w4_pack}, {"vj_ds41_fitq_w4_gu", gu},
                {"vj_ds41_fitq_w4_act", w4_act}, {"vj_ds41_fitq_w4_combine", combine},
                {vmds41::verify_ar_symbol(), ar}};
            if (!missing || t != 2) s.ds41_verify_k["vj_ds41_fitq_groups"] = groups;
            s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
            const vmds41::FitqRoute route{0x10000000,0x20000000,0x30000000,V+64,V+21000,0x5000000,72};
            const uint64_t status = s.io + offsetof(IoBlock, status);
            vjds41spec::K7GuFusedArgs g{route.gate,route.up,mf::fitq_t3_bytes(768,5120),0x6000000,0x7000000,
                route.x,route.ids,V+22000,V+28000,V+29000,status,5120,768,2240,2880,72,10.f};
            vjds41spec::K7DownArgs d{};
            d.down_img = route.scratch; d.sh_down_img = 0x8000000; d.expert_stride = mf::fitq_t3_bytes(5120,768);
            d.eaq = g.eaq; d.eas = g.eas; d.easum = g.easum; d.idx = g.idx; d.w = V+30000; d.status = status;
            d.inter = 768; d.q3_stride = 336; d.w4_stride = 432; d.experts = 72;
            d.ar.out = V+31008; d.ar.n = 3; d.ar.me = t;
            for (unsigned j = 0; j < 3; ++j) {
                d.ar.peer_rx[j] = 0x9000000 + j*0x100000;
                d.ar.peer_flag[j] = 0xa000000 + j*0x100000;
            }
            s.rx = d.ar.rx = d.ar.peer_rx[t]; s.flag = d.ar.flag = d.ar.peer_flag[t];
            // Typed ring write with start_pos at byte 24, then the signed stages.
            for (unsigned i = 0; i < 11; ++i) {
                if (!t) {
                    auto& l = e.plan_.launches.emplace_back();
                    l.kernel = vmplan::Kernel::Ds41K7;
                    l.layer = i == 10 ? -1 : 0;
                    if (i && i < 8) l.attrs["fitq_stage"] = i - 1;
                    l.tag = !i ? vmds41::kTagRingWrite : i < 8 ? vmds41::kTagFitq : i == 8 ? vmds41::kTagK7Gu :
                            i == 9 ? vmds41::kTagK7Down : vmds41::kTagHead;
                    if (i && i < 10) { l.attrs["fitq_signed"] = 1; l.attrs["fitq_format"] = mf::VJ_FMT_FITQ_T3; }
                }
                s.op_launch.push_back(i);
                auto& sd = s.standalone.emplace_back();
                sd.launch = i; sd.kernel_object = 10+i; sd.kernarg_va = P + i*256;
                sd.grid_x = sd.wg_x = 256; sd.grid_y = 1; sd.bar0_epoch_off = UINT32_MAX;
                auto& args = s.standalone_args->emplace_back(4);
                if (!i) {
                    vmling::Dispatch ring;
                    uint32_t off = 0;
                    CHECK(vmds41::pack_ring_write({g.x, 0x90000000, 20480, 65536, 1, 32, 0, 128},
                                                   &ring, &off, nullptr));
                    CHECK(off == 24);
                    s.pos_patches.push_back({0, off, 0, 1});
                    args = ring.args;
                    sd.symbol = ring.symbol;
                } else if (i < 8) {
                    vmling::Dispatch stage;
                    CHECK(vmds41::pack_fitq_route(i-1, route, &stage, nullptr));
                    args = stage.args; sd.symbol = stage.symbol;
                } else if (i == 8) { args.resize(sizeof g); std::memcpy(args.data(), &g, sizeof g); }
                else if (i == 9) { args.resize(sizeof d); std::memcpy(args.data(), &d, sizeof d); }
                sd.kernarg_bytes = args.size();
                auto& tl = s.launches.emplace_back();
                tl.kernel_object = sd.kernel_object; tl.bar0_epoch_off = UINT32_MAX;
                s.ds41_verify_layout.launches[i] = {{g.x,20480,64},{g.idx,24,21000},{g.eaq,5376,22000},
                    {g.eas,672,28000},{g.easum,672,29000},{d.w,24,30000},{d.ar.out,20480,31008}};
            }
            s.kernarg_host.resize(11*kKernargBytes);
        }
        const bool cache = enabled && !missing && (ids.size() == 257 || ids.size() == 16384);
        if (cache) {
            constexpr auto kind = prefix12g::RegionKind::Hidden;
            prefix12g::Layout layout{{{kind, 0, 1, 0, 0, 16}}};
            for (auto& s : r.st) s.prefix_kv_regions.push_back({V,16,0,1,0,0,uint8_t(kind)});
            e.prefix_cache_ = std::make_unique<prefix12g::PrefixCache>(layout, 131072);
            e.prefix_cache_on_ = true;
        }
        uint32_t pos = 0;
        int32_t next = -1;
        std::string why;
        if (!e.prefill_batch(r, ids, &pos, &next, &why, false)) { std::fprintf(stderr, "%s\n", why.c_str()); CHECK(false); }
        CHECK(pos == ids.size() && next == 42 && be->heads == 1 && !r.dspark_window.end);
        for (auto p : be->pos) CHECK(p == pos);
        if (enabled && !missing) {
            CHECK(be->scalar == 1);
            unsigned done = 0;
            for (auto m : be->widths) {
                CHECK(m <= cap && m <= prefix12g::prefill_span(ids.data(), ids.size(), done, 128));
                done += m;
            }
            CHECK(done + 1 == pos);
            if (ids.size() == 16384) CHECK(be->widths.size() == 128*11 && be->widths.front() == 12);
        } else CHECK(be->widths.empty() && be->scalar == pos);
        if (cache && ids.size() == 16384) {
            const auto stats = e.prefix_cache_->stats();
            CHECK(stats.saved_chunks == 128 && stats.save_hashes == 128 && stats.saved_windows == 4);
            CHECK(e.prefix_cache_->check_invariants());
        } else if (cache) {
            auto followup = ids;
            followup[129] ^= 1; // rewrite after Assistant, not at an aligned chunk
            followup.insert(followup.end(), 160, 9);
            be->prompt = &followup;
            uint32_t reused = 0;
            pos = 0;
            CHECK(e.prefill_batch(r, followup, &pos, &next, &why, false, &reused));
            CHECK(reused == 129 && pos == followup.size() && be->scalar == 2 && be->heads == 2);
            for (auto p : be->pos) CHECK(p == pos);
            CHECK(e.prefix_cache_->check_invariants());
        }
    }
};
} // namespace vegajet::vmengine

// The no-draft scheduler above caps verify at 12. Exercise the separate
// fast-prefill V2 emitter directly, including multi-slice and short W4 tails.
static void check_v2(unsigned n, unsigned chunk) {
    using namespace fitq_prefill_v2;
    InputsV2 a{1, 2, 3, 0x100000, 0x200000, 0x300000, n, 72, 28, 32};
    LayoutV2 l(0x10000000, n, chunk);
    unsigned first = 0, cm = 0, off = 0, step = 0;
    constexpr unsigned order[] = {0, 4, 1, 1, 2, 1, 3, 5, 6, 7};
    CHECK(run_moe(a, l, 4, 5, 6, 0x400000, 8,
        [&](const char* name, unsigned wg, unsigned gx, unsigned gy, const auto& args) {
            CHECK(step < std::size(order) && !std::strcmp(name, symbols[order[step]]));
            using T = std::decay_t<decltype(args)>;
            if constexpr (std::is_same_v<T, GroupArgsV2>) {
                cm = std::min(n - first, l.stage_rows);
                CHECK(args.m == cm && args.ids == a.ids + first * 28 && args.weights == a.wt + first * 32);
                CHECK(wg == 256 && gx == a.experts && gy == 1);
            } else if constexpr (std::is_same_v<T, fitq_verify::W4Gu>) {
                const unsigned m = std::min(12u, cm - off);
                CHECK(args.m == m && args.x == a.x + (first + off) * 20480);
                CHECK(step == 7 ? (wg == 256 && gx == 20 && gy == m) :
                      (wg == 1024 && gx == 24 && gy == (m > 8 ? 3u : 2u)));
            } else if constexpr (std::is_same_v<T, vjds41spec::K7DownArgs>) {
                CHECK(args.pad == std::min(12u, cm - off) && args.down_img == l.result + off * 6 * 20480);
                CHECK(args.idx == l.compact + off * 24 && args.w == args.idx + cm * 24);
                CHECK(args.ar.out == 0x400000 + (first + off) * 20480 && args.easum + args.pad * 672 <= l.up);
                CHECK(wg == 128 && gx == 320 && gy == 1);
                off += args.pad;
                if (off == cm) { first += cm; off = step = 0; }
                else step = 7;
                return true;
            }
            ++step;
            return true;
        }));
    CHECK(first == n && !off && !step);
}

int main() {
    for (unsigned n : {1u, 9u, 11u, 32u, 41u, 65u, 128u, 129u, 169u, 255u, 256u})
        for (unsigned chunk : {0u, 12u, 64u, 128u}) check_v2(n, chunk);
    using Test = vegajet::vmengine::Ds41PrefillSafetyTest;
    std::vector<int32_t> turns(257);
    for (unsigned i = 0; i < turns.size(); ++i) turns[i] = 2 + i%113;
    turns[12] = turns[13] = turns[128] = vegajet::prefix12g::kAssistant;
    Test::run(turns, false, 12);
    Test::run(turns, true, 12, true);
    for (auto cap : {2,7,12}) Test::run(turns, true, cap);
    Test::run(std::vector<int32_t>(16384, 5), true, 12);
    std::puts("FITQ no-draft prefill: ordered committed rows, grouped route and scalar tail OK");
}
