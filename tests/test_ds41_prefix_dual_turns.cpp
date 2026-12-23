// Prefix cache with the dual plan (raw + DSpark verify) on real pack metadata, no device: which steps still run after a hit, for raw and
// drafting requests, a longer prompt, a change inside a chunk, a short prompt, a second turn, a restart from the spill, and a damaged spill.
// Every token step writes position- and token-dependent bytes into all KV regions, so a wrong restore changes the final KV digest.
#include "core/ds41_bringup.hpp"
#include "core/ds41_defaults.hpp"
#include "core/prefix_cache_12g.hpp"
#include "core/vm_engine.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " #x " " + why); } while (0)
namespace vegajet::vmengine {
struct TurnBackend : MockBackend {
    std::set<std::string> have; Replica* owner = nullptr; std::vector<int32_t> feed; size_t steps = 0; std::vector<int32_t> answer; size_t said = 0;
    TurnBackend() : MockBackend(3, uint64_t(30.2 * (1ull << 30)), [](const auto&) { return 0; }) {
        std::ifstream f(std::getenv("BLK_KERNELS")); for (std::string s; f >> s;) have.insert(s);
    }
    bool computes() const override { return true; }
    bool supports_batch_dispatch() const override { return true; }
    uint32_t compute_units(uint32_t) const override { return 60; }
    bool peer_buffers(uint32_t rank, uint64_t bytes, uint64_t, uint64_t* rx, uint64_t* flag) override { *rx = 0x400000000000ull + (uint64_t(rank) << 32); *flag = *rx + bytes; return true; }
    bool kernel(uint32_t rank, const std::string& n, uint64_t* ko, std::string* why) override { if (!have.count(n)) { if (why) *why = "no kernel " + n; return false; } return MockBackend::kernel(rank, n, ko, why); }
    uint64_t bind_kapatch_table(const void*, uint64_t) override { return 0x500000000000ull; }
    // A 12-row prompt pass does not say its rows here; the engine reports them (kv_cover) before it saves, and a save waits first.
    size_t rows = 0;
    bool submit_batch_dispatches(uint32_t, const std::vector<BatchDispatch>&, std::string*) override { return true; }
    void catch_up() { if (owner) while (pos < std::min<size_t>(owner->kv_cover.end, prompt)) start(), write_kv(uint32_t(pos)), ++pos, ++rows; }
    bool wait(uint32_t rank, std::string* why) override { catch_up(); return MockBackend::wait(rank, why); }
    // KV of position p depends on all tokens up to p and on the run that wrote each of them (`run`: another grouping of the same tokens
    // gives other bytes on the cards). Ratio-1 rows carry their run number, so any state can be checked against its own rows.
    uint32_t run = 0; std::vector<uint32_t> runs; std::vector<uint64_t> chain;
    const auto* row1() const { for (const auto& g : owner->st[0].prefix_kv_regions) if (g.kind == 1 && g.ratio == 1) return &g; throw std::runtime_error("no ratio-1 rows"); }
    void begin() {  // the state on the cards holds [0, pos): whose rows are they?
        const auto* g = row1(); std::string w; runs.assign(pos, 0); chain.clear();
        for (size_t p = 0; p < pos; ++p) if (!download(0, &runs[p], g->va + p * g->row_stride, 4, &w)) throw std::runtime_error(w);
    }
    void write_kv(uint32_t p) {
        if (runs.size() <= p) runs.resize(p + 1, run);
        while (chain.size() <= p) { const size_t i = chain.size(); chain.push_back(((i ? chain[i - 1] : 1469598103934665603ull) ^ uint64_t(feed.at(i) + 7) ^ (uint64_t(runs[i]) << 40)) * 1099511628211ull); }
        const uint64_t h = chain[p];
        for (uint32_t t = 0; t < 3; ++t) for (const auto& g : owner->st[t].prefix_kv_regions) {
            uint64_t off = 0, n = g.bytes;
            if (g.kind == 0) n = g.bytes / g.win_slots, off = n * (p % g.win_slots);
            else if (g.kind == 1 || g.kind == 2) { if ((p + 1) % g.ratio) continue; n = g.row_stride, off = uint64_t(p / g.ratio) * n; }
            std::vector<uint8_t> v(n); for (size_t i = 0; i < n; ++i) v[i] = uint8_t((h >> (i % 7 * 8)) + i + g.layer);
            if (g.kind == 1 && g.ratio == 1) std::memcpy(v.data(), &runs[p], 4);
            std::string w; if (!upload(t, g.va + off, v.data(), n, &w)) throw std::runtime_error(w);
        }
    }
    bool submit_tokens(const TokenSubmission* subs, size_t n, size_t, std::string* why) override {
        catch_up(); if (owner) start(), write_kv(uint32_t(pos)), ++pos, ++steps;
        for (size_t t = 0; t < n; ++t) {
            IoBlock io{}; io.next = pos >= prompt && said < answer.size() ? answer[said] : 11;
            if (!upload(subs[t].rank, owner->st[t].io, &io, sizeof io, why)) return false;
            if (owner->raw_view && !upload(subs[t].rank, owner->raw_view->st[t].io, &io, sizeof io, why)) return false;
        }
        if (pos >= prompt && said < answer.size()) feed.push_back(answer[said++]);
        return true;
    }
    bool fresh = false; void start() { if (fresh) begin(), fresh = false; }
    size_t pos = 0, prompt = 0;
};
struct Ds41DualPlanTest {
    static void run(const std::string& path) {
        std::string why; CHECK(apply_ds41_cli_defaults(path).error.empty());
        bringup::Options bo; bo.tp = 3; bringup::Result b; CHECK(bringup::open_and_plan(path, bo, &b, &why) && b.ok());
        std::vector<bringup::SourceTensor> ov; CHECK(bringup::resolve_source_overrides(b, &ov, &why)); auto ex = bringup::build_executor(b, ov, &why); CHECK(ex);
        const std::string dir = std::getenv("VJ_PREFIX_CACHE_DIR"); std::filesystem::remove_all(dir); std::filesystem::create_directories(dir);
        std::vector<int32_t> ids; std::shared_ptr<TurnBackend> be; std::unique_ptr<VmEngine> e; Replica* r = nullptr;
        const auto open = [&] {
            e.reset(); be = std::make_shared<TurnBackend>(); Options opt; opt.tp = 3; opt.dp = 1; opt.max_batch_slots = 1; opt.ctx = 32768; opt.upload_weights = false; opt.eos = prefix12g::kEos;
            if (const char* w = std::getenv("VJ_DS41_PREFILL_CED_CONE"); w && *w == '1') opt.ds41_engram_sources = b.engram_sources, opt.ds41_engram_tables = b.engram_tables_path;  // wide passes read the Engram rows
            opt.plan_override = std::make_shared<const vmplan::TokenPlan>(b.plan);
            for (const auto& o : ov) opt.source_overrides[o.name] = o.bytes;
            opt.tokenize = [&](const serve::GenerateRequest&) { return ids; }; opt.detokenize = [](int32_t id) { return std::to_string(id) + " "; };
            e = VmEngine::create(*ex, be, opt, &why); CHECK(e); r = e->reps_.front().get(); CHECK(r->raw_view && e->prefix_cache_on_); be->owner = r;
        };
        // Run one prompt; returns how many prompt steps really ran, checks the KV against a run without any cache.
        const auto ask = [&](const std::vector<int32_t>& p, bool raw, std::vector<int32_t> answer = {}, uint32_t run = 0, int cut = 0, int stop_after = 0) {
            ids = p; be->feed = p; be->steps = be->said = be->rows = 0; be->answer = answer; be->prompt = p.size(); serve::GenerateRequest q; q.spec_off = raw; q.max_tokens = answer.empty() ? 1 : cut ? cut : 64; be->run = run; be->fresh = true; int sent = 0;
            const auto hits = e->prefix_cache_hit_tokens_; const auto k = e->prefix_cache_->match(p.data(), uint32_t(p.size()));
            // the skipped tokens are known before the run: the deepest anchor; the mock must write from there on
            be->pos = 0; if (!std::getenv("VJ_PREFIX_CACHE_BYPASS")) next_skip(*e, p, raw, &be->pos); const size_t skip = be->pos;
            auto res = e->generate(q, [&](std::string_view) { return ++sent != stop_after; }); why = res.error; CHECK(res.error.empty());
            CHECK(e->prefix_cache_hit_tokens_ - hits == skip && res.prefix_reused_tokens == skip); (void)k;
            CHECK(r->st[0].prefix_kv_regions.back().va == r->raw_view->st[0].hc_va);  // the saved hidden row stays the raw plan's
            check_kv(*be, *r, be->pos); return p.size() - skip;
        };
        const auto text = [](size_t n, int seed) { std::vector<int32_t> v; uint32_t x = uint32_t(seed); for (size_t i = 0; i < n; ++i) x = x * 1103515245u + 12345u, v.push_back(1000 + int32_t((x >> 9) % 60000)); return v; };
        open();
        if (const char* out = std::getenv("RAW_PLAN_DUMP")) {  // symbol, grid, and the scalar words an index-launch filter looks at
            const auto& st = r->raw_view->st[0]; std::ofstream f(out);
            for (size_t i = 0; i < st.standalone.size(); ++i) { const auto& d = st.standalone[i]; const auto& a = (*st.standalone_args)[i]; f << d.symbol << ' ' << d.grid_x << ' ' << d.grid_y; const bool q = d.symbol.find("fp4_row") != std::string::npos;
                if (q || d.symbol.find("trunk_gemv") != std::string::npos) for (size_t o = q ? 16 : 40, k = 0; k < 3 && o + 4 <= a.size(); ++k, o += 4) { uint32_t v; std::memcpy(&v, a.data() + o, 4); f << ' ' << v; }
                f << '\n'; }
            return;
        }
        if (const char* w = std::getenv("VJ_DS41_PREFILL_CED_CONE"); w && *w == '1') {
            // Wide reading: early rows skip upper layers, so only section ends (every VJ_DS41_CONE_ANCHOR_STRIDE tokens), turns and the
            // prompt end are save points. check_kv in ask() compares every restored state with the rows of a full run.
            const auto points = [&](const char* st) {
                ::setenv("VJ_DS41_CONE_ANCHOR_STRIDE", st, 1); const uint32_t k = uint32_t(std::atoi(st)); std::printf("save points every %s tokens\n", st);
                for (const size_t n : {size_t(1), size_t(127), size_t(128), size_t(129), size_t(511), size_t(512), size_t(513), size_t(3083)}) {
                    const auto X = text(n, int(100 + n + 5000 * k)); size_t z = ask(X, true); CHECK(z == n); z = ask(X, true); const size_t y = ask(X, false); std::printf("  %zu tokens: again %zu, drafting %zu\n", n, z, y); if (n >= 129) CHECK(z == 1 && y == 1);
                    if (n < 513) continue;
                    auto Y = X; Y[n / 2] ^= 5; z = ask(Y, true); std::printf("  %zu tokens, changed at %zu: %zu read\n", n, n / 2, z); CHECK(z == n - n / 2 / k * k); z = ask(Y, true); CHECK(z == 1);
                    auto Z = X; { auto x = text(300, 77); Z.insert(Z.end(), x.begin(), x.end()); } z = ask(Z, true); std::printf("  %zu tokens, 300 more: %zu read\n", n, z); CHECK(z == 300);
                }
                CHECK(e->prefix_cache_->check_invariants());
            };
            points("4096"); points("1024"); points("512");
            e.reset(); std::filesystem::remove_all(dir); std::puts("PASS wide"); return;
        }
        const auto A = text(600, 1);
        const char* sw = std::getenv("VJ_DS41_DUAL_PROMPT_BATCH"); const bool batched = sw && *sw == '1';
        std::printf("raw   cold 600: %zu\n", ask(A, true)); std::printf("      %zu single steps, %zu rows in batches\n", be->steps, be->rows); CHECK(batched ? be->steps == 1 && be->rows == 599 : be->steps == 600 && !be->rows); const size_t again = ask(A, true); std::printf("raw   same again: %zu\n", again); CHECK(again == 1);
        size_t s = ask(A, false); std::printf("draft same 600 : %zu\n", s); CHECK(s == 1); CHECK(r->dspark_window.ready(600));
        auto L = A; { auto x = text(300, 2); L.insert(L.end(), x.begin(), x.end()); } s = ask(L, true); std::printf("raw   longer, shares 600 of 900: %zu\n", s); CHECK(s == 300);
        auto D = A; D[300] ^= 5; s = ask(D, true); std::printf("raw   differs at token 300: %zu\n", s); CHECK(s == 600 - 256);
        const auto B = text(1500, 9); ask(B, true); auto E = B; E[1300] ^= 5; s = ask(E, true); std::printf("raw   1500, differs at 1300: %zu\n", s); CHECK(s == 1500 - 1280);
        s = ask(E, false); std::printf("draft the same: %zu\n", s); CHECK(s == 1);
        const auto S = text(60, 3); ask(S, true); s = ask(S, true); std::printf("raw   short 60, second time: %zu\n", s); s = ask(S, false); std::printf("draft short 60: %zu\n", s); CHECK(s == 1);
        // chat: prompt ends with the assistant header; the answer ends with EOS; the next turn holds all of it
        auto C = text(400, 4); C.push_back(prefix12g::kAssistant); auto ans = text(40, 5); auto T2 = C; T2.insert(T2.end(), ans.begin(), ans.end()); T2.push_back(prefix12g::kEos); const size_t end = T2.size();
        auto said = ans; said.push_back(prefix12g::kEos); ask(C, true, said); T2.push_back(prefix12g::kUser); { auto x = text(200, 6); T2.insert(T2.end(), x.begin(), x.end()); } T2.push_back(prefix12g::kAssistant);
        s = ask(T2, true); std::printf("raw   second turn, %zu tokens, %zu of them known: %zu\n", T2.size(), end, s); CHECK(s == T2.size() - end);
        // The same for an answer cut by the token limit and for one the user stopped: all but the last token sent are known.
        for (const int way : {0, 1}) {
            auto C2 = text(300 + way, 20 + way); C2.push_back(prefix12g::kAssistant); const auto a2 = text(40, 30 + way); ask(C2, true, a2, 0, way ? 0 : 20, way ? 20 : 0);
            auto N = C2; N.insert(N.end(), a2.begin(), a2.begin() + 20); N.push_back(prefix12g::kUser); { auto x = text(50, 40); N.insert(N.end(), x.begin(), x.end()); }
            s = ask(N, true); std::printf("raw   after an answer %s at 20 tokens: %zu of %zu read\n", way ? "stopped by the user" : "cut", s, N.size()); CHECK(s == N.size() - (C2.size() + 19));
        }
        // Rows and window of one state from two runs: run 1 stores a chunk, run 2 reads the same tokens again without restoring
        // (as after an evicted save point) and stores its own save points behind them. check_kv fails if they are ever combined.
        {
            auto M1 = text(200, 50), M2 = M1; M2.resize(150); { auto x = text(105, 51); M2.insert(M2.end(), x.begin(), x.end()); } auto M3 = M2; { auto x = text(200, 52); M3.insert(M3.end(), x.begin(), x.end()); }
            const auto again = [&](const std::vector<int32_t>& p, uint32_t run) { ::setenv("VJ_PREFIX_CACHE_BYPASS", "1", 1); ask(p, true, {}, run); ::unsetenv("VJ_PREFIX_CACHE_BYPASS"); };
            const auto n0 = e->prefix_cache_->stats().nodes; again(M1, 1); const auto n1 = e->prefix_cache_->stats().nodes; again(M1, 1); CHECK(n1 == n0 + 1 && e->prefix_cache_->stats().nodes == n1);  // same rows: stored once
            again(M2, 2); CHECK(e->prefix_cache_->stats().nodes == n1 + 1);  // other rows for the first 128 tokens, kept apart
            s = ask(M2, true, {}, 3); CHECK(s == 1); s = ask(M1, true, {}, 3); CHECK(s == 1); s = ask(M2, false, {}, 3); CHECK(s == 1); s = ask(M3, true, {}, 4); CHECK(s == 200);
            auto G = text(256, 53); again(G, 1); s = ask(G, true, text(200, 54), 5); CHECK(s == 1);  // the replay of the last prompt token rewrites the last row of a full chunk
            CHECK(e->prefix_cache_->check_invariants()); e->prefix_cache_->flush(); open(); s = ask(M2, true, {}, 6); CHECK(s == 1); s = ask(M1, true, {}, 6); CHECK(s == 1); s = ask(M3, true, {}, 6); CHECK(s == 1);
            CHECK(e->prefix_cache_->check_invariants()); std::puts("same tokens with different rows from two runs: never combined, also after a restart");
        }
        // restart: only the spill is left
        const auto P = text(1000, 8); ask(P, true); e->prefix_cache_->flush(); const auto disk = e->prefix_cache_->stats(); std::printf("spill: %llu records, %.1f MB\n", (unsigned long long)disk.persisted_records, disk.disk_bytes / 1e6);
        open(); s = ask(P, true); std::printf("raw   1000 after a restart: %zu\n", s); CHECK(s == 1); s = ask(P, false); std::printf("draft the same: %zu\n", s); CHECK(s == 1);
        // damage every record: flip one byte in the middle, then reopen
        e.reset(); size_t files = 0; for (auto& f : std::filesystem::recursive_directory_iterator(dir)) if (f.is_regular_file() && f.file_size() > 4096) { std::fstream x(f.path(), std::ios::in | std::ios::out | std::ios::binary); x.seekg(f.file_size() / 2); char c; x.get(c); x.seekp(f.file_size() / 2); x.put(char(c ^ 1)); ++files; }
        open(); s = ask(P, true); std::printf("raw   1000 after damage to %zu files: %zu (%llu checksum failures)\n", files, s, (unsigned long long)e->prefix_cache_->stats().checksum_failures); CHECK(files && s == 1000);
        // A prompt part that skipped layers: no save point until 128 complete positions followed, no rows if they are missing.
        CHECK(e->prefix_cache_->check_invariants());
        const auto Q = text(512, 11); ids = Q; prefix12g::SaveCursor cur(Q); const auto saved = [&] { return e->prefix_cache_->stats().saved_windows; };
        const auto save = [&](uint32_t p) { const auto k = saved(); CHECK(e->prefix_cache_save_boundary(*r, Q, p, cur, false, true, {})); return saved() - k; };
        r->kv_cover = {}; r->kv_cover.full(0, 100); r->kv_cover.partial(100, 100, true); r->kv_cover.full(200, 56); CHECK(!save(256)); r->kv_cover.full(256, 71); CHECK(!save(327));
        r->kv_cover.full(327, 1); CHECK(save(328) == 1); CHECK(!save(329));                      // 200 + 128 = 328; 329 was never reported
        r->kv_cover = {}; r->kv_cover.full(0, 100); r->kv_cover.partial(100, 100, false); r->kv_cover.full(200, 312); const auto c0 = e->prefix_cache_->stats().saved_chunks; CHECK(!save(512) && e->prefix_cache_->stats().saved_chunks == c0);
        r->kv_cover = {}; r->kv_cover.full(64, 448); CHECK(!save(512));                             // a gap nobody reported
        std::puts("incomplete state: every save refused");
        e.reset(); std::filesystem::remove_all(dir); std::puts("PASS");
    }
    static void next_skip(VmEngine& e, const std::vector<int32_t>& p, bool raw, size_t* out) {
        // dry restore into nothing: the plan alone
        const uint32_t limit = uint32_t(p.size()); *out = 0; if (!limit) return;
        prefix12g::StateIO io; io.write = [](size_t, uint64_t, const uint8_t*, size_t, std::string*) { return true; }; io.read = [](size_t, uint64_t, uint8_t*, size_t, std::string*) { return false; };
        prefix12g::RestorePlan plan; auto q = e.prefix_requirements_; q.prompt_tokens = uint32_t(p.size()); q.max_replay_tokens = q.prompt_tokens - 1; std::string w;
        if (e.prefix_cache_->restore(p.data(), limit, io, [](std::string*) { return true; }, &plan, &w, q)) *out = plan.net_skipped_tokens;
    }
    static void check_kv(TurnBackend& be, Replica& r, size_t n) {
        std::string why; std::vector<std::vector<uint8_t>> got; const auto grab = [&] { std::vector<std::vector<uint8_t>> v; for (uint32_t t = 0; t < 3; ++t) for (const auto& g : r.st[t].prefix_kv_regions) { size_t len = g.kind == 1 || g.kind == 2 ? n / g.ratio * g.row_stride : g.bytes; std::vector<uint8_t> x(len); if (len) CHECK(be.download(t, x.data(), g.va, len, &why)); v.push_back(std::move(x)); } return v; };
        got = grab(); be.start(); for (size_t p = 0; p < n; ++p) be.write_kv(uint32_t(p)); const auto want = grab(); for (size_t i = 0; i < got.size(); ++i) if (got[i] != want[i]) { const auto& g = r.st[0].prefix_kv_regions[i % r.st[0].prefix_kv_regions.size()]; size_t b = 0; while (got[i][b] == want[i][b]) ++b; std::printf("card %zu region %zu kind %u layer %u ratio %u stride %u slots %u: %zu bytes, first difference at %zu\n", i / r.st[0].prefix_kv_regions.size(), i % r.st[0].prefix_kv_regions.size(), g.kind, g.layer, g.ratio, g.row_stride, g.win_slots, got[i].size(), b); if (i == 54) std::printf("  got %02x %02x %02x %02x want %02x %02x %02x %02x; steps %zu pos %zu, scratch hc %d\n", got[i][0], got[i][1], got[i][2], got[i][3], want[i][0], want[i][1], want[i][2], want[i][3], be.steps, be.pos, int(g.va == r.raw_view->st[0].hc_va)); }
        CHECK(got == want);
    }
};
}
int main(int argc, char** argv) {
    if (argc < 2 || !vegajet::bringup::is_pack_dir(argv[1])) return 77;
    try { vegajet::vmengine::Ds41DualPlanTest::run(argv[1]); } catch (const std::exception& e) { std::fprintf(stderr, "FAIL %s\n", e.what()); return 1; }
}
