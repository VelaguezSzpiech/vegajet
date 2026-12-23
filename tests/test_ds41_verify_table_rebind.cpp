// VJ_DS41_VERIFY_TABLE_REBIND: every table moved to a new 256-position block against a freshly built one, whole context, M = 2..6, three ranks.
// Real pack metadata, real lowering and packet emitter on a sparse host arena. No device; payload uploads are dropped.
#include "core/ds41_bringup.hpp"
#include "core/ds41_defaults.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include "core/ds41_verify_idx.hpp"
#include "core/ds41_verify_pass.hpp"
#include "core/vm_engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " #x " " + why); } while (0)
namespace vegajet::vmengine {
struct PlanBackend : MockBackend {
    std::set<std::string> have;
    PlanBackend() : MockBackend(3, uint64_t(30.2 * (1ull << 30)), [](const auto&) { return 0; }) {
        std::ifstream f(std::getenv("BLK_KERNELS")); for (std::string s; f >> s;) have.insert(s);
    }
    bool computes() const override { return true; }
    bool supports_batch_dispatch() const override { return true; }
    uint32_t compute_units(uint32_t) const override { return 60; }
    bool peer_buffers(uint32_t rank, uint64_t bytes, uint64_t, uint64_t* rx, uint64_t* flag) override {
        *rx = 0x400000000000ull + (uint64_t(rank) << 32); *flag = *rx + bytes; return true;
    }
    bool kernel(uint32_t rank, const std::string& n, uint64_t* ko, std::string* why) override {
        if (!have.count(n)) { if (why) *why = "no kernel " + n; return false; }
        return MockBackend::kernel(rank, n, ko, why);
    }
    bool upload(uint32_t rank, uint64_t va, const void* s, size_t n, std::string* why) override { return n > (1u << 20) || MockBackend::upload(rank, va, s, n, why); }
    uint64_t bind_kapatch_table(const void*, uint64_t) override { return 0x500000000000ull; }
    bool submit_batch_dispatches(uint32_t, const std::vector<BatchDispatch>&, std::string*) override { return true; }
};
using Full = Ds41VerifyTemplateCache::FullEntry;
struct Fixture {
    std::string why; std::shared_ptr<PlanBackend> be; std::unique_ptr<VmEngine> e; bringup::Result b; std::unique_ptr<universal::Executor> ex;
    uint32_t ctx = uint32_t(std::atoi(std::getenv("VEGAJET_CTX")));
    std::string name(uint64_t ko) { for (auto& k : be->state()[0].kernels) if (k.second == ko) return k.first; return "?"; }
};
}
#include "core/ds41_verify_host_zero.hpp"
#include <algorithm>
#include <map>
namespace vegajet::vmengine {
using namespace ds41hot;
struct Ds41DualPlanTest {
    using Cache = Ds41VerifyTemplateCache;
    static bool eq(const BatchDispatch& a, const BatchDispatch& b) {
        return a.kernel_object == b.kernel_object && a.grid_x == b.grid_x && a.grid_y == b.grid_y && a.grid_z == b.grid_z && a.wg_x == b.wg_x && a.wg_y == b.wg_y &&
            a.wg_z == b.wg_z && a.kernarg_bytes == b.kernarg_bytes && !std::memcmp(a.kernarg, b.kernarg, sizeof a.kernarg) && a.barrier == b.barrier &&
            a.system_collective == b.system_collective && a.bar0_collective == b.bar0_collective && a.bar0_tropical == b.bar0_tropical &&
            a.bar0_epoch_stream == b.bar0_epoch_stream && a.bar0_uc == b.bar0_uc && a.bar0_tiles == b.bar0_tiles && a.bar0_epoch == b.bar0_epoch && a.bar0_va == b.bar0_va;
    }
    static bool eq(const Cache::Patch& a, const Cache::Patch& b) {
        const auto &p = a.position, &q = b.position; const auto &u = a.undo, &v = b.undo;
        return a.kind == b.kind && a.packet == b.packet && a.offset == b.offset && a.token == b.token && a.mirror_epoch == b.mirror_epoch && a.layer == b.layer &&
            a.experts == b.experts && a.topk == b.topk && a.down_packet == b.down_packet && p.arg == q.arg && p.offset == q.offset && p.kind == q.kind && p.div == q.div &&
            p.base == q.base && p.stride == q.stride && u.base == v.base && u.undo == v.undo && u.slots == v.slots && u.bytes == v.bytes;
    }
    static bool eq(const Cache::Word& a, const Cache::Word& b) { return a.op == b.op && a.mirror == b.mirror && a.offset == b.offset && a.packet == b.packet && a.bias == b.bias; }
    template <class T> static bool same(const std::vector<std::vector<T>>& a, const std::vector<std::vector<T>>& b) {
        if (a.size() != b.size()) return false;
        for (size_t t = 0; t < a.size(); ++t) if (a[t].size() != b[t].size() || !std::equal(a[t].begin(), a[t].end(), b[t].begin(), [](const T& x, const T& y) { return eq(x, y); })) return false;
        return true;
    }
    static void run(const std::string& path) {
        std::string why;
        CHECK(apply_ds41_cli_defaults(path).error.empty());
        bringup::Options bo; bo.tp = 3; bringup::Result b;
        CHECK(bringup::open_and_plan(path, bo, &b, &why) && b.ok());
        std::vector<bringup::SourceTensor> ov; CHECK(bringup::resolve_source_overrides(b, &ov, &why));
        auto ex = bringup::build_executor(b, ov, &why); CHECK(ex);
        Options opt; opt.tp = 3; opt.dp = 1; opt.max_batch_slots = 1; const uint32_t ctx = opt.ctx = uint32_t(std::atoi(std::getenv("VEGAJET_CTX"))); opt.upload_weights = false;
        opt.plan_override = std::make_shared<const vmplan::TokenPlan>(b.plan);
        opt.ds41_engram_sources = b.engram_sources; opt.ds41_engram_tables = b.engram_tables_path;
        for (const auto& o : ov) opt.source_overrides[o.name] = o.bytes;
        opt.tokenize = [](const serve::GenerateRequest& r) { return std::vector<int32_t>(r.prompt.size(), 1); };
        opt.detokenize = [](int32_t id) { return std::to_string(id); };
        auto be = std::make_shared<PlanBackend>();
        unsetenv("VJ_DS41_VERIFY_TABLE_REBIND");
        auto e = VmEngine::create(*ex, be, opt, &why); CHECK(e);
        auto& r = *e->reps_.front();
        if (std::getenv("VJ_DIAG_TF_NAMES")) {  // the diagnosis rows of raw fallback steps need these values in the raw view
            CHECK(r.raw_view && r.raw_view->raw_seed);
            bool hcur = false, fpre = false;
            for (const auto& l : r.raw_view->st[0].launch_writes) for (const auto& w : l) {
                hcur |= w.name.size() >= 4 && w.name.compare(w.name.size() - 4, 4, "hcur") == 0; fpre |= w.name == "$fpre"; }
            std::printf("raw view: hcur %d fpre %d hc %d, %zu launches\n", int(hcur), int(fpre), int(r.raw_view->st[0].hc_va != 0), r.raw_view->st[0].launches.size());
        }
        std::map<uint64_t, std::string> sym; for (auto& k : be->state()[0].kernels) sym[k.second] = k.first;
        const auto fresh = [&] { auto p = std::make_unique<Replica>(); p->ranks = r.ranks; p->st = r.st; p->ds41_verify_templates = std::make_shared<Cache>(); return p; };
        const auto prepare = [&](Replica& s, uint32_t pos, uint32_t M, bool rebind, double* us = nullptr) {
            setenv("VJ_DS41_VERIFY_TABLE_REBIND", rebind ? "1" : "0", 1);
            Ds41VerifyPass pass{}; pass.prepare_only = true; pass.allow_fitq_prune = true; pass.cp = vjcoprune::config_from_env(); int32_t preds[16]{};
            const auto t0 = std::chrono::steady_clock::now();
            CHECK(e->prefill_chunk(s, nullptr, pos, M, &why, preds, true, false, 0, &pass));
            if (us) *us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        };
        // The live path: position / epoch / undo / coprune words of this very step, both ways the engine writes them.
        const auto live = [&](const Full& fe, uint32_t pos, uint32_t M, bool words) {
            auto packets = fe.packets; auto st = r.st; Ds41VerifyPass pass{}; pass.allow_fitq_prune = true; pass.cp = vjcoprune::config_from_env();
            for (size_t t = 0; t < 3; ++t) {
                st[t].epoch = 1000 + fe.ar_setup_epochs[t]; st[t].handoff_epoch = 77;
                if (words && t < fe.words.size()) ds41_replay_full(fe.words[t], fe.patches[t], packets[t], e->plan_, st[t], M, pos, &pass);
                else for (const auto& p : fe.patches[t]) ds41_apply_patch(p, packets[t], 0, e->plan_, st[t], M, pos, &pass);
            }
            return packets;
        };
        const uint32_t blocks = ctx / 256u; size_t checks = 0, moved = 0; std::set<uint32_t> ends; std::set<std::string> changed; std::vector<double> tm, tb;
        const auto compare = [&](Replica& s, uint32_t pos, uint32_t M, int expect) {
            const bool expect_moved = expect != 0;
            auto& c = *s.ds41_verify_templates; const size_t before = c.full.size(); double us = 0, ub = 0;
            std::vector<std::vector<BatchDispatch>> old; if (!c.full.empty()) old = c.full.back().packets;
            if (!c.full.empty()) c.full.back().replay = std::make_shared<const hostzero::Replay>(c.full.back().packets.front(), true);
            prepare(s, pos, M, true, &us); { const bool built = c.full.size() != before; if (expect_moved) CHECK(!built); }
            auto& fe = c.full.back(); CHECK(fe.valid && fe.keys.size() == 3);
            if (expect_moved) { CHECK(!fe.replay); ++moved; tm.push_back(us); ends.insert(pos | 255u);
                for (size_t t = 0; t < 3; ++t) for (size_t i = 0; i < old[t].size(); ++i) { auto x = old[t][i]; if (!eq(x, fe.packets[t][i])) { x.grid_x = fe.packets[t][i].grid_x; CHECK(eq(x, fe.packets[t][i])); changed.insert(sym[x.kernel_object]); } } }
            auto fp = fresh(); auto& f = *fp; prepare(f, pos, M, false, &ub); if (expect_moved) tb.push_back(ub); const auto& g = f.ds41_verify_templates->full.front();
            CHECK(fe.keys == g.keys && same(fe.patches, g.patches) && same(fe.words, g.words) && fe.engram_cuts == g.engram_cuts && fe.ar_setup_epochs == g.ar_setup_epochs && fe.hit_units == g.hit_units);
            for (bool w : {false, true}) CHECK(same(live(fe, pos, M, w), live(g, pos, M, w)));
            ++checks;
        };
        const auto mean = [](const std::vector<double>& v) { double a = 0; for (double x : v) a += x; return v.empty() ? 0. : a / double(v.size()); };
        for (uint32_t M = 2; M <= 6; ++M) {
            auto sp = fresh(); auto& s = *sp; const size_t m0 = moved;
            compare(s, 128, M, 0); compare(s, 256, M, 1);            // both below 512: the index selection is left out of both tables
            compare(s, 511, M, 0); compare(s, 600, M, 0);            // a window across 512 and the first long position: real plan changes, must be built
            const uint32_t offs[] = {0, 100, 256 - M, 255};          // block start, middle, last window inside, window across the block end
            for (uint32_t k = 3; k < blocks; ++k) { const uint32_t p = 256 * k + offs[k % 4]; if (p + M <= ctx) compare(s, p, M, 1); }
            compare(s, ctx - 256, M, 1 - int(s.ds41_verify_templates->full.back().keys[0].score_end == ctx - 1)); compare(s, 700, M, 1); compare(s, ctx - M, M, 1); // context end, back, context end
            uint32_t x = 12345 + M; for (int k = 0; k < 40; ++k) { x = x * 1103515245u + 12345u; const uint32_t p = 768 + (x >> 8) % (ctx - 768 - M); compare(s, p, M, (p | 255u) == s.ds41_verify_templates->full.back().keys[0].score_end ? 0 : 1); }
            // A table whose scoring grid is not what the plan says must be refused, untouched, and built fresh instead.
            auto& c = *s.ds41_verify_templates; auto& fe = c.full.back(); size_t hit = 0;
            for (auto& d : fe.packets[2]) if (sym[d.kernel_object].find("idx_score") != std::string::npos && ++hit == 8) d.grid_x += 256;
            CHECK(hit == 8); const auto keep = fe.packets; const size_t n = c.full.size(); const auto end = fe.keys[0].score_end; const uint32_t p = end == 1023 ? 2048 : 800;
            prepare(s, p, M, true); CHECK(c.full.size() == n + 1); size_t bad = 0; for (auto& q : c.full) bad += q.keys[0].score_end == end && same(q.packets, keep); CHECK(bad == 1);
            // Switch off: no table is ever moved.
            auto op = fresh(); auto& o = *op; prepare(o, 5000, M, false); prepare(o, 6000, M, false); CHECK(o.ds41_verify_templates->full.size() == 2);
            std::printf("M=%u: %zu moved tables equal to fresh ones, %zu packets per card\n", M, moved - m0, keep[0].size());
        }
        std::printf("PASS ctx %u: %zu comparisons, %zu moved, %zu different block ends (last %u), 3 cards; packets whose grid changed:", ctx, checks, moved, ends.size(), *ends.rbegin());
        for (auto& n : changed) std::printf(" %s", n.c_str()); std::printf("; move %.0f us, build %.0f us (CPU means, whole prepare call)\n", mean(tm), mean(tb));
    }
};
}
int main(int c, char** v) try { vegajet::vmengine::Ds41DualPlanTest::run(v[1]); return 0; } catch (const std::exception& e) { std::fprintf(stderr, "FAIL %s\n", e.what()); return 1; }
