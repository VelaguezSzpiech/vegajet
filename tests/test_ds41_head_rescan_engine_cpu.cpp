// SPDX-License-Identifier: AGPL-3.0-only
// Exercise real generate -> prefill/step -> GuardedGreedy, replacing only the
// device math with indexed raw scores. No model files or GPU backend.
#include "core/dfly2_drafter.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/ds41_head_rescan.hpp"
#include <cstdio>
#include <cstdlib>

namespace vegajet::vmengine {
#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (0)
using Head = vjds41spec::HeadArgs;
using Pair = sampling::certified_head::Pair;
using Row = std::vector<float>;
constexpr uint32_t vocab = 129280;

// Independent ascending dense oracle. Do not use the certificate's bounds,
// partial enumeration, winner comparison or presence implementation here.
static Pair dense(const Row& row, const std::vector<int32_t>& history, int banned = -1) {
    Pair best;
    for (uint32_t i = 0; i < vocab; ++i) {
        if (int(i) == banned) continue;
        float value = row[i];
        if (std::find(history.begin(), history.end(), int(i)) != history.end()) value -= 1.5f;
        if (value > best.value) best = {value, i};
    }
    return best;
}

struct HeadBackend final : MockBackend {
    HeadBackend() : MockBackend(3, 512ull << 20, [](const auto&) { return -1; }) {}
    bool computes() const override { return true; }
    bool supports_batch_dispatch() const override { return true; }
    std::array<Head, 3> heads{}; // indexed by physical backend rank
    std::vector<Row> rows;
    std::vector<int32_t> consumed;
    std::array<std::vector<uint32_t>, 3> chunks;
    size_t parts = 0, peer_reads = 0, drains = 0;
    int pending = -1;
    bool corrupt = false, fail_peer = false, omit_store = false, fail_drain = false;
    void reset(std::vector<Row> data) {
        CHECK(pending == -1);
        rows = std::move(data);
        consumed.clear(); chunks = {}; parts = peer_reads = drains = 0;
        corrupt = fail_peer = omit_store = fail_drain = false;
    }
    bool submit_tokens(const TokenSubmission* subs, size_t n, size_t, std::string* why) override {
        CHECK(n == 3 && pending == -1);
        const auto& row = rows.at(consumed.size());
        const auto raw = dense(row, {});
        for (size_t t = 0; t < n; ++t) {
            const auto& q = subs[t];
            CHECK(q.count == 1 && q.rank == (t + 2) % 3);
            const auto& l = q.launches->front();
            CHECK(l.direct_bytes == sizeof(Head) && l.direct_kernarg);
            auto& h = heads[q.rank];
            std::memcpy(&h, l.direct_kernarg, sizeof h);
            CHECK(h.me == t && h.tp_n == 3 && h.epoch && l.grid_x == 360 * 256);
            IoBlock io{};
            const auto va = h.out_next - offsetof(IoBlock, next);
            CHECK(read(q.rank, va, &io, sizeof io));
            if (!t) consumed.push_back(io.token);
            CHECK(io.position + 1 == consumed.size() && io.token == consumed.back());
            io.next = raw.id;
            std::memcpy(&io.reserved[11], &raw.value, 4);
            if (fail_peer && t == 2) io.status = 2;
            CHECK(upload(q.rank, va, &io, sizeof io, why));
            std::array<uint32_t, 720> wire{};
            for (uint32_t i = 0; i < h.rows; ++i) {
                auto& winner = wire[360 + (i / 8) % 360];
                if (i < 2880 && !(i % 8)) winner = h.row0 + i;
                else if (row[h.row0 + i] > row[winner]) winner = h.row0 + i;
            }
            for (size_t g = 0; g < 360; ++g) std::memcpy(&wire[g], &row[wire[g+360]], 4);
            CHECK(upload(q.rank, h.part, wire.data(), sizeof wire, why));
        }
        return true;
    }
    bool download_many(const DownloadRequest* q, size_t n, std::string* why) override {
        CHECK(n == 3 && pending == -1);
        const bool partial = q[0].bytes == 2880;
        if (partial) ++parts; else ++peer_reads;
        for (size_t t = 0; t < n; ++t) {
            CHECK(q[t].rank == (t + 2) % 3);
            const auto& h = heads[q[t].rank];
            CHECK(q[t].va == (partial ? h.part : h.out_next - offsetof(IoBlock, next)));
            CHECK(q[t].bytes == (partial ? 2880 : sizeof(IoBlock)));
        }
        return MockBackend::download_many(q, n, why);
    }
    bool submit_batch_dispatches(uint32_t rank, const std::vector<BatchDispatch>& ds, std::string* why) override {
        CHECK(pending == -1 && ds.size() == 1 && parts > 0);
        const auto& d = ds.front();
        CHECK(d.kernel_object == state()[rank].kernels.at("vj_ds41_head_rescore_list"));
        CHECK(d.kernarg_bytes == 64 && sizeof(vjds41list::Args) == 64);
        vjds41list::Args a;
        std::memcpy(&a, d.kernarg, 64);
        const auto& h = heads[rank];
        const auto n = a.n_cands;
        CHECK(n && n <= 4096 && a.rows == h.rows && a.dim == 5120 && a.eps == h.eps);
        CHECK(a.x == h.x && a.gamma == h.gamma && a.w == h.w && a.ws == h.ws);
        CHECK(a.cand_ids && a.out_scores >= a.cand_ids + 4*n && a.cand_ids != h.part);
        CHECK(d.wg_x == 256 && d.wg_y == 1 && d.wg_z == 1);
        CHECK(d.grid_x == 256*((n+7)/8) && d.grid_y == 1 && d.grid_z == 1);
        chunks[h.me].push_back(n);
        std::vector<uint32_t> ids(n);
        Row scores(n);
        CHECK(read(rank, a.cand_ids, ids.data(), 4*n) && read(rank, a.out_scores, scores.data(), 4*n));
        for (uint32_t j = 0; j < n; ++j) {
            CHECK(ids[j] < h.rows && std::isnan(scores[j]));
            scores[j] = rows.at(consumed.size() - 1)[h.row0 + ids[j]];
            if (corrupt) scores[j] += 1.f;
        }
        if (!omit_store) CHECK(upload(rank, a.out_scores, scores.data(), 4*n, why));
        pending = rank;
        return true;
    }
    bool wait(uint32_t rank, std::string*) override {
        if (pending >= 0) {
            CHECK(int(rank) == pending);
            pending = -1;
            ++drains;
            return !fail_drain;
        }
        return true;
    }
    bool download(uint32_t rank, void* dst, uint64_t va, size_t bytes, std::string* why) override {
        CHECK(pending == -1);
        return MockBackend::download(rank, dst, va, bytes, why);
    }
};

struct Ds41HeadRescanTest {
    static void bind(VmEngine& e, const std::shared_ptr<HeadBackend>& be) {
        e.be_ = be;
        e.emb_rows_ = vocab;
        e.opt_.ctx = 64;
        e.opt_.cache_policy = 0x80000000u; // keep token/position in IoBlock for the mock KV ledger
        e.opt_.tokenize = [](const auto&) { return std::vector<int32_t>{7}; };
        e.opt_.detokenize = [](int32_t id) { return std::to_string(id); };
        auto& l = e.plan_.launches.emplace_back();
        l.kernel = vmplan::Kernel::Ds41Head; l.tag = vmds41::kTagHead;
        auto& r = *e.reps_.emplace_back(std::make_unique<Replica>());
        r.ranks = {2, 0, 1};
        r.st.resize(3);
        for (uint32_t t = 0; t < 3; ++t) {
            auto& s = r.st[t];
            auto& arena = be->arena(r.ranks[t]);
            s.io = arena.alloc(64);
            s.has_device_argmax = s.has_device_tropical_argmax = s.head_sharded = true;
            s.head_row0 = 43104*t; s.logits_n = t == 2 ? 43072 : 43104;
            s.logits_va = arena.alloc(s.logits_n * 4); // deliberately unwritten
            auto& w = s.weights.emplace_back();
            w.rows = s.logits_n; w.row0 = s.head_row0; w.cols = 5120; w.genesis_w4 = 1;
            w.bytes = 2880*w.rows; w.va = arena.alloc(w.bytes); w.scale_va = w.va + 2560*w.rows;
            vmds41::HeadIn in;
            in.x_bytes = 4*5120; in.x = arena.alloc(in.x_bytes); in.gamma = t ? arena.alloc(in.x_bytes) : 0;
            in.w = w.va; in.ws = w.scale_va; in.part_bytes = 2880; in.part = arena.alloc(2880);
            in.bar = arena.alloc(128); in.out_next = s.io + offsetof(IoBlock, next);
            in.status = s.io + offsetof(IoBlock, status);
            in.tp_n = 3; in.me = t; in.dim = w.cols; in.rows = w.rows; in.row0 = w.row0;
            for (int j = 0; j < 3; ++j) { in.peer_flag[j] = arena.alloc(128); in.peer_pair[j] = arena.alloc(128); }
            vmling::Dispatch d;
            std::string why;
            CHECK(vmds41::pack_head(in, &d, &why));
            auto& sd = s.standalone.emplace_back();
            sd.symbol = d.symbol; sd.grid_x = d.grid_x; sd.wg_x = d.wg_x;
            sd.kernarg_bytes = d.kernarg_bytes; sd.kernarg_va = arena.alloc(512);
            CHECK(be->kernel(r.ranks[t], sd.symbol, &sd.kernel_object, &why));
            s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
            s.standalone_args->push_back(d.args);
            auto& launch = s.launches.emplace_back();
            launch.kernel_object = sd.kernel_object; launch.grid_x = sd.grid_x; launch.kernarg = sd.kernarg_va;
            launch.direct_kernarg = s.standalone_args->front().data(); launch.direct_bytes = d.args.size();
            s.kernarg_host.resize(kKernargBytes);
            const auto off = offsetof(Head, epoch);
            s.handoff_patch.push_back({sd.kernarg_va + off, 0, off});
        }
    }

    static void run() {
        unsetenv("VJ_DS41_HEAD_RESCAN"); unsetenv("VJ_LOOP_GUARD");
        setenv("VEGAJET_SPEC_CASCADE", "0", 1);
        auto be = std::make_shared<HeadBackend>();
        VmEngine e;
        bind(e, be);
        auto& r = *e.reps_[0];
        std::vector<std::string> pieces;
        auto generate = [&](float penalty = 1.5f) {
            pieces.clear();
            serve::GenerateRequest req;
            req.spec_off = true;
            req.max_tokens = be->rows.size(); req.sampling.presence_penalty = penalty;
            req.sampling.presence_window = 20480;
            auto result = e.generate(req, [&](std::string_view s) { pieces.emplace_back(s); return true; });
            CHECK(!r.head_rescan && be->pending < 0 && result.completion_tokens == pieces.size());
            return result;
        };
        Row peaked(vocab, -30.f);
        peaked[7] = 10; peaked[43109] = peaked[129279] = 9.25f;
        be->reset({peaked});
        CHECK(generate().finish == serve::FinishReason::Error && be->consumed.empty());
        for (int flag = 0; flag <= 1; ++flag) {
            if (flag) setenv("VJ_DS41_HEAD_RESCAN", "1", 1);
            be->reset({peaked});
            CHECK(generate(0).error.empty() && pieces == std::vector<std::string>{"7"});
            CHECK(!be->parts && !be->peer_reads && !be->drains);
            for (const auto& k : be->state()) CHECK(!k.kernels.count(vjds41list::kListSymbol));
        }
        // Observe IDs through generate and independently check the final score
        // bits through the same engine selector (the public sink only gets text).
        auto check_bits = [&](const Row& row, int banned = -1) {
            ScalarHeadRescan selector(*be, r, e.plan_, vocab);
            IoBlock io;
            CHECK(be->read(r.ranks[0], r.st[0].io, &io, sizeof io));
            selector.capture(io);
            sampling::PresenceWindow history(20480); history.accept(7);
            CHECK(selector.select(history, 1.5f, banned).identical(dense(row, {7}, banned)));
        };
        be->reset({peaked});
        CHECK(generate().error.empty() && pieces == std::vector<std::string>{"43109"});
        CHECK(be->parts == 1 && be->peer_reads == 1 && be->drains == 3);
        for (const auto& c : be->chunks) CHECK(c.size() == 1);
        check_bits(peaked);
        // Force both a retained penalized winner and turnovers in different
        // stripes and ranks, checking adjusted FP32 bits (not just raw bits).
        for (uint32_t j = 0; j < 32; ++j) {
            Row row(vocab, -20.f);
            row[7] = 10.12345f;
            row[(j * 17989 + 90001) % vocab] = j % 2 ? 8.78123f : 7.999f;
            be->reset({row});
            CHECK(generate().error.empty() && pieces == std::vector<std::string>{std::to_string(dense(row, {7}).id)});
            check_bits(row);
        }
        Row flat(vocab, 1.25f); flat[7] = 2.75f;
        be->reset({flat});
        CHECK(generate().error.empty() && pieces == std::vector<std::string>{"0"});
        CHECK(be->drains == 33 && be->parts == 1);
        for (size_t t = 0; t < 3; ++t) {
            auto expected = std::vector<uint32_t>(10, 4096);
            expected.push_back(t == 2 ? 2112 : 2144);
            CHECK(be->chunks[t] == expected);
        }
        check_bits(flat);
        Row loop(vocab, -20.f), follow(vocab, -20.f);
        loop[5] = 31; loop[6] = 10; loop[43107] = 9;
        follow[6] = 10; follow[5] = 9;
        setenv("VJ_LOOP_GUARD", "1", 1);
        int attempts = 0;
        e.opt_.detokenize = [&](int32_t id) {
            return id == 5 && !attempts++ ? std::string(256, 'x') : std::to_string(id);
        };
        be->reset({loop, follow});
        CHECK(generate().error.empty());
        CHECK(be->consumed == std::vector<int32_t>({7, 6})); // no extra forward pass for rejected 5
        // Only 6 was accepted: 5 must still be unseen and the ban must have expired.
        CHECK(pieces == std::vector<std::string>({"6", "5"}) && attempts == 2);
        CHECK(be->parts == 2 && be->chunks[2].empty());
        attempts = 0;
        be->reset({loop});
        CHECK(generate().error.empty() && pieces == std::vector<std::string>{"6"});
        CHECK(be->parts == 1 && be->chunks[0].size() == 2 && be->chunks[1].size() == 1);
        check_bits(loop, 5);
        e.opt_.detokenize = [](int32_t) { return std::string(256, 'x'); };
        be->reset({loop});
        CHECK(generate().finish == serve::FinishReason::Stop && pieces.empty() && be->consumed.size() == 1);
        unsetenv("VJ_LOOP_GUARD");
        be->reset({peaked}); be->fail_peer = true;
        CHECK(generate().finish == serve::FinishReason::Error && !be->parts && !be->drains);
        be->reset({peaked}); be->corrupt = true;
        CHECK(generate().finish == serve::FinishReason::Error && pieces.empty() && be->drains == 1);
        be->reset({peaked}); be->omit_store = true;
        CHECK(generate().finish == serve::FinishReason::Error && pieces.empty() && be->drains == 1);
        be->reset({peaked}); be->fail_drain = true;
        CHECK(generate().finish == serve::FinishReason::Error && pieces.empty() && be->drains == 1);
        be->reset({peaked});
        r.sched_active = true;
        CHECK(generate().finish == serve::FinishReason::Error && be->consumed.empty());
        r.sched_active = false;
        e.plan_.launches[0].attrs["head_q2_screen"] = 1;
        CHECK(generate().finish == serve::FinishReason::Error && be->consumed.empty());
        e.plan_.launches[0].attrs.clear();
        // Dual-plan spec_off: only the raw view has a usable descriptor.
        // Both final prompt and next scalar step must use its scratch.
        r.raw_view = std::make_unique<Replica>();
        r.raw_view->raw_owner = &r;
        r.raw_view->ranks = r.ranks;
        r.raw_view->st.swap(r.st);
        r.st.resize(3);
        e.raw_plan_ = std::make_unique<vmplan::TokenPlan>(e.plan_);
        e.opt_.detokenize = [](int32_t id) { return std::to_string(id); };
        be->reset({peaked, peaked});
        CHECK(generate().error.empty() && !r.raw_view->head_rescan);
        CHECK(pieces == std::vector<std::string>({"43109", "129279"}));
        CHECK(be->consumed == std::vector<int32_t>({7, 43109}) && be->parts == 2);
        std::puts("PASS: scalar TP3 129280 dense ID/FP32 35/35, default/zero bypass, list ABI/grid, chunks, redraw, fail-closed");
    }
};
} // namespace vegajet::vmengine

int main() {
    try { vegajet::vmengine::Ds41HeadRescanTest::run(); }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
