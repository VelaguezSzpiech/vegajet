// SPDX-License-Identifier: AGPL-3.0-only
// Real pack metadata + sparse host arena. No device, weight stream or emulated
// model math. Distinct fake head tokens make a wrong program observable.
#include "core/ds41_bringup.hpp"
#include "core/ds41_defaults.hpp"
#include "core/ds41_verify_pass.hpp"
#include "core/ds41_raw_fast_replay.hpp"
#include "core/ds41_seeded_replay.hpp"
#include "core/vm_engine.hpp"
#include "core/vm_weight_upload.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace vegajet::vmengine {
#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " #x); } while (0)

struct RecordingBackend : MockBackend {
    RecordingBackend() : MockBackend(3, uint64_t(30.2 * (1ull << 30)), [](const auto&) { return 0; }) {}
    bool computes() const override { return true; }
    bool supports_batch_dispatch() const override { return true; }
    uint32_t compute_units(uint32_t) const override { return 60; }
    bool peer_buffers(uint32_t rank, uint64_t bytes, uint64_t, uint64_t* rx, uint64_t* flag) override {
        *rx = 0x400000000000ull + (uint64_t(rank) << 32);
        *flag = *rx + bytes;
        return true;
    }
    const Replica* owner = nullptr;
    std::vector<size_t> counts;
    bool fail_wait = false, fail_peer = false;
    uint32_t waits = 0, batches = 0;
    bool submit_batch_dispatches(uint32_t, const std::vector<BatchDispatch>& ds, std::string*) override {
        CHECK(!ds.empty());
        ++batches;
        return true;
    }
    bool download(uint32_t rank, void* dst, uint64_t va, size_t bytes, std::string* why) override {
        // Two real verify/rollback cycles with zero accepted drafts are
        // required before the governor is allowed to choose zero. Predict 0
        // in every verify row; proposals always predict 7.
        if (owner && va == owner->st[rank].batch_toks_va) {
            std::memset(dst, 0, bytes);
            return true;
        }
        return MockBackend::download(rank, dst, va, bytes, why);
    }
    bool wait(uint32_t rank, std::string* why) override {
        ++waits;
        if (fail_wait && rank == 1) { if (why) *why = "injected drain failure"; return false; }
        return true;
    }
    bool submit_tokens(const TokenSubmission* subs, size_t n, size_t stride, std::string* why) override {
        CHECK(owner && n == 3 && stride == kKernargBytes);
        const auto count = subs[0].count;
        counts.push_back(count);
        const bool raw = count == 343 || count == 364;
        CHECK(raw || count == 618 || count == 620 || count == 54);
        for (size_t t = 0; t < n; ++t) {
            const auto& s = owner->st[t];
            const auto& q = subs[t];
            CHECK(q.rank == t && q.count == count && q.kernargs->size() >= count * stride);
            if (count == 364 && rawfast::seeded_raw_fast_replay_enabled()) {
                // Direct-only indexed replay never gathers the 343 VM slots.
                CHECK(std::all_of(q.kernargs->begin(), q.kernargs->end(), [](auto b) { return b == 0; }));
            }
            size_t taps = 0, rings = 0, body = 0;
            const auto& names = state()[t].kernels;
            for (size_t i = 0; i < count; ++i) {
                const auto& l = q.launches->at(i);
                CHECK(l.kernel_object && l.direct_kernarg && l.direct_bytes && l.workgroup_x && l.grid_x % l.workgroup_x == 0);
                if (!raw) continue;
                const auto& r = owner->raw_view->st[t];
                if (body < r.launches.size() && l.direct_kernarg == r.launches[body].direct_kernarg) {
                    CHECK(l.grid_x == r.launches[body].grid_x);
                    CHECK(l.kernel_object == r.launches[body++].kernel_object);
                } else if (l.kernel_object == names.at("vj_ds41_hc_pre")) {
                    uint64_t x = 0;
                    std::memcpy(&x, l.direct_kernarg, sizeof x);
                    CHECK(x == r.hc_va && body && r.standalone[body].layer == 37 + int(taps));
                    ++taps;
                } else if (l.kernel_object == names.at("vj_ds41_ring_fuse")) {
                    uint32_t pos = 0;
                    std::memcpy(&pos, l.direct_kernarg + 24, 4);
                    CHECK(pos == expected_pos);
                    ++rings;
                }
            }
            if (raw) CHECK(body == 343 && taps == rings && taps == (count == 364 ? 3u : 0u));
            if (count == 54) {
                if (!t) {
                    // Deliberately bad proposal confidence forces the governor down to k=0.
                    std::vector<uint32_t> reply(1 + 2*s.dspark_ids.size(), 7);
                    CHECK(read(t, s.dspark_did0_va, &reply[0], sizeof reply[0]));
                    const float confidence = -100.f;
                    for (size_t j = 0; j < s.dspark_ids.size(); ++j)
                        std::memcpy(&reply[1+s.dspark_ids.size()+j], &confidence, 4);
                    CHECK(upload(t, s.dspark_readback_va, reply.data(), reply.size()*4, why));
                }
            } else {
                IoBlock io{};
                io.next = raw ? 23 : 42;
                if (fail_peer && t == 2) io.status = 2;
                CHECK(upload(t, s.io, &io, sizeof io, why));
            }
        }
        if (count == 364) ++expected_pos;
        return true;
    }
    uint32_t expected_pos = 0;
};

struct Ds41DualPlanTest {
    static void run(const std::string& path) {
        setenv("VJ_DS41_DSPARK", "1", 1);
        setenv("VEGAJET_DS41_VERIFY", "12", 1);
        setenv("VJ_DS41_IKEY_MXFP4", "1", 1);
        setenv("VJ_DS41_DEPTH_GOV", "1", 1);
        setenv("VJ_DS41_DEPTH_GOV_RAW_STEP", "1", 1);
        setenv("VJ_DS41_DEPTH_GOV_RAW_MS", "1", 1);
        setenv("VJ_DS41_DEPTH_GOV_REPROBE", "3", 1);
        setenv("VEGAJET_PREFIX_CACHE", "0", 1);
        setenv("VEGAJET_SPEC_CASCADE", "0", 1);
        unsetenv("VJ_DS41_DUAL_PLAN_RAW");
        // Resolve the promoted TP3 draft plan before lowering. This metadata
        // fixture needs no pack-local FR-Spec file or caller's shell defaults.
        setenv("VEGAJET_TP", "3", 1);
        const auto shortlist = std::filesystem::path(__FILE__).parent_path() / "data/dspark_shortlist_32k.bin";
        setenv(dspark::kEnvVar, shortlist.c_str(), 1);
        CHECK(apply_ds41_serve_defaults(path, false, false).error.empty());
        bringup::Options bo;
        bringup::Result b;
        std::string why;
        if (!bringup::open_and_plan(path, bo, &b, &why) || !b.ok()) throw std::runtime_error("pack: " + why);
        std::vector<bringup::SourceTensor> overrides;
        CHECK(bringup::resolve_source_overrides(b, &overrides, &why));
        auto ex = bringup::build_executor(b, overrides, &why);
        CHECK(ex);
        Options opt;
        opt.tp = 3;
        opt.ctx = 131088;
        opt.upload_weights = false;
        opt.plan_override = std::make_shared<const vmplan::TokenPlan>(b.plan);
        opt.tokenize = [](const serve::GenerateRequest& r) { return std::vector<int32_t>(r.prompt.size(), 1); };
        opt.detokenize = [](int32_t id) { return std::to_string(id); };
        std::array<uint64_t, 3> baseline{};
        std::array<std::vector<std::vector<uint8_t>>, 3> descriptors;
        {
            auto be = std::make_shared<RecordingBackend>();
            auto e = VmEngine::create(*ex, be, opt, &why);
            if (!e) throw std::runtime_error(why);
            const auto& r = *e->replicas().front();
            CHECK(!e->raw_plan() && !r.raw_view && e->plan().launches.size() == 674);
            for (unsigned t = 0; t < 3; ++t) {
                baseline[t] = be->arena(t).used();
                descriptors[t] = *r.st[t].standalone_args;
            }
        }
        setenv("VJ_DS41_DUAL_PLAN_RAW", "1", 1);
        const auto rejected = [&](const char* reason, uint64_t capacity = 0) {
            auto probe = std::make_shared<RecordingBackend>();
            if (capacity) probe->arena(2).slab.size = capacity;
            auto request = opt;
            request.upload_weights = true;
            CHECK(!VmEngine::create(*ex, probe, request, &why));
            if (why.find(reason) == std::string::npos) throw std::runtime_error(why);
            for (unsigned t = 0; t < 3; ++t) CHECK(!probe->arena(t).used());
        };
        setenv("VJ_DS41_PREFILL_CED_CONE", "1", 1);
        rejected("conflicts with VJ_DS41_PREFILL_CED_CONE");
        unsetenv("VJ_DS41_PREFILL_CED_CONE");
        setenv("VEGAJET_DS41_VERIFY", "6", 1);
        rejected("M=12");
        setenv("VEGAJET_DS41_VERIFY", "12", 1);
        rejected("granted DSpark M=12", baseline[2]);  // rank 2 lacks the mandatory headroom
        auto be = std::make_shared<RecordingBackend>();
        auto e = VmEngine::create(*ex, be, opt, &why);
        if (!e) throw std::runtime_error(why);
        auto& r = *e->replicas().front();
        be->owner = &r;
        CHECK(r.raw_view && e->raw_plan() && e->raw_plan()->launches.size() == 383);
        CHECK(e->plan().launches.size() == 674 && !std::strcmp(std::getenv("VEGAJET_DS41_VERIFY"), "12"));
        for (unsigned t = 0; t < 3; ++t) {
            const auto& s = r.st[t];
            const auto& a = r.raw_view->st[t];
            CHECK(s.ds41_verify && s.hybrid_verify_rows == 12 && s.batch_M == 12 && !a.ds41_verify);
            CHECK(descriptors[t] == *s.standalone_args && s.launches.size() == 674 && a.launches.size() == 343);
            CHECK(a.values && a.values != s.values && a.bar && a.bar != s.bar && a.hc_va != s.hc_va);
            CHECK(a.kernargs != s.kernargs && a.rx == s.rx && a.flag == s.flag && !a.uploaded_bytes);
            const auto extra = be->arena(t).used() - baseline[t];
            CHECK(extra > 0 && extra <= (12u << 20));
            CHECK(a.weights.size() == 1044 && s.weights.size() == 1125);
            std::map<std::string, const WeightRec*> lookup;
            for (const auto& w : s.weights) CHECK(lookup.emplace(w.name, &w).second);
            for (const auto& w : a.weights) {
                const auto& x = *lookup.at(w.name);
                CHECK(x.va == w.va && x.scale_va == w.scale_va && x.row_il_va == w.row_il_va);
                CHECK(x.bytes == w.bytes && (!w.bytes || w.va) && x.split == w.split);
                CHECK(x.rows == w.rows && x.cols == w.cols && x.row0 == w.row0 && x.col0 == w.col0);
                CHECK(x.row_il == w.row_il && x.expert_w_stride == w.expert_w_stride && x.genesis_w4 == w.genesis_w4);
            }
            CHECK(a.prefix_kv_regions.size() == 54 && s.prefix_kv_regions.size() == 54);
            for (size_t j = 0; j < 54; ++j) {
                const auto& x = a.prefix_kv_regions[j];
                const auto& y = s.prefix_kv_regions[j];
                CHECK(x.va && x.va == y.va && x.bytes == y.bytes && x.kind == y.kind && x.layer == y.layer);
            }
            std::printf("rank %u: 1044 weights, 54 KV aliases, %llu private bytes, raw 383 -> 343 bound, spec 674 M=12\n",
                        t, static_cast<unsigned long long>(extra));
        }
        if (rawfast::seeded_raw_fast_replay_enabled()) {
            const auto& states = r.raw_view->st;
            std::vector<std::vector<uint64_t>> rows(2);
            for (const auto& a : states) {
                CHECK(a.ds41_en_va.size() == 2 && a.ds41_en_host_bytes);
                for (size_t j = 0; j < 2; ++j) rows[j].push_back(a.ds41_en_va[j].second);
            }
            CHECK(rawfast::whole_rows_safe(states, rows, states[0].ds41_en_host_bytes));
        }
        auto generate = [&](bool off, size_t len, int n) {
            serve::GenerateRequest req;
            req.spec_off = off; req.prompt.assign(len, 'x'); req.max_tokens = n;
            be->counts.clear(); be->expected_pos = len + 2;
            std::vector<int> tokens;
            auto res = e->generate(req, [&](std::string_view s) { tokens.push_back(std::stoi(std::string(s))); return true; });
            if (!res.error.empty() || res.finish == serve::FinishReason::Error || res.completion_tokens != unsigned(n)) {
                std::fprintf(stderr, "generation off=%d prompt=%zu completion=%u batches=%u submissions:", off, len,
                             res.completion_tokens, be->batches);
                for (auto c : be->counts) std::fprintf(stderr, " %zu", c);
                throw std::runtime_error("generate: " + res.error);
            }
            return tokens;
        };
        CHECK(generate(true, 3, 3) == std::vector<int>({23,23,23}));
        CHECK(be->counts == std::vector<size_t>(5,343) && !r.dspark_window.end);
        CHECK(generate(false, 130, 1) == std::vector<int>({42}));
        CHECK(be->counts.size() == 130 && be->counts[0] == 343 && be->counts[1] == 343);
        CHECK(std::count(be->counts.begin(), be->counts.end(), 618) == 127 && be->counts.back() == 620);
        CHECK(r.dspark_window.ready(130));
        // Force a full-width verify after the mixed prompt (not just a
        // capacity check). The recording backend supplies zero predictions.
        const auto batches = be->batches;
        int32_t ids[12]{}, preds[12]{};
        Ds41VerifyPass pass{};
        if (!e->prefill_chunk(r, ids, 130, 12, &why, preds, true, false, 0, &pass))
            throw std::runtime_error("M=12: " + why);
        CHECK(be->batches > batches);
        be->batches = 0;
        const auto tokens = generate(false, 2, 7);
        CHECK(tokens == std::vector<int>({42,0,0,23,23,23,23}));
        CHECK(be->batches && std::count(be->counts.begin(), be->counts.end(), 54) == 4);
        CHECK(std::count(be->counts.begin(), be->counts.end(), 364) == 4 && r.dspark_window.ready(8));
        CHECK(r.st[0].epoch == r.raw_view->st[0].epoch && r.st[0].hybrid_verify_rows == 12);
        const auto epoch = r.st[0].epoch;
        int32_t next = 0;
        CHECK(e->step(r, 23, 8, &next, &why) && next == 42 && r.dspark_window.ready(9));
        CHECK(r.st[0].epoch > epoch);
        be->expected_pos = 9;
        be->fail_wait = true;
        const auto waits = be->waits;
        CHECK(!e->raw_step(r, 42, 9, &next, &why, true, true, true));
        CHECK(why == "injected drain failure" && be->waits == waits + 3 && !r.dspark_window.end);
        be->fail_wait = false;
        CHECK(generate(false, 2, 1) == std::vector<int>({42}));
        be->expected_pos = 2;
        be->fail_peer = true;
        CHECK(!e->raw_step(r, 42, 2, &next, &why, true, true, true));
        CHECK(why == "DS41 raw rank 2 kernel status 2" && !r.dspark_window.end);
        be->fail_peer = false;
        // Retry after the failed seed, then alternate both real schedules
        // across the SOL grid cuts and back to the initial band. The mock
        // checks the live grid, kernel, tap placement and ring cursor above.
        for (uint32_t pos : {3, 127, 128, 511, 512, 513, 1}) {
            for (bool seed : {false, true}) {
                const auto before = r.st.front().epoch;
                const auto handoff = r.st.front().handoff_epoch;
                be->expected_pos = pos;
                CHECK(e->raw_step(r, 23, pos, &next, &why, true, true, seed) && next == 23);
                CHECK(be->counts.back() == (seed ? 364u : 343u));
                for (size_t t = 0; t < 3; ++t) {
                    CHECK(r.st[t].epoch > before && r.st[t].handoff_epoch >= handoff);
                    CHECK(r.st[t].epoch == r.raw_view->st[t].epoch);
                    CHECK(r.st[t].handoff_epoch == r.raw_view->st[t].handoff_epoch);
                }
            }
        }
        std::puts("PASS: m1, raw prefix + 128 seeds, M=12, governor k=0 + seed, return to spec, drain and peer errors");
    }
};
}  // namespace vegajet::vmengine

int main(int argc, char** argv) {
    const char* path = std::getenv("VJ_DS41_PACK");
    if ((!path || !*path) && argc > 1) path = argv[1];
    if (!path || !*path || !vegajet::bringup::is_pack_dir(path)) return 77;
    try { vegajet::vmengine::Ds41DualPlanTest::run(path); }
    catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
