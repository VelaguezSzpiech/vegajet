// SPDX-License-Identifier: AGPL-3.0-only
// No pack/device. Exercise the real prompt scheduler, linear packet expansion,
// scalar step and window publication with a tiny deterministic CPU backend.
#include "core/dfly2_drafter.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/prefill_planner.hpp"
#include "core/vm_engine.hpp"
#include "ops/kernels/vj_ds41_verify_compact.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

namespace vegajet::vmengine {
namespace {
constexpr uint64_t V = 0x100000, B = 0x200000, P = 0x300000, Tap = 100;
constexpr unsigned lengths[] = {1,2,11,12,13,127,128,129,255,256,257,4095,4096,4097};

// State is deliberately sensitive to absolute position, ordered pool read/write,
// lookback across batch cuts, all three tap slots and displaced ring values.
struct State {
    std::array<uint32_t, 128> kv{}, draft{};
    std::array<uint32_t, 4> pool{};
    uint32_t pos = 0, history = 0, next = 0;
    void row(uint32_t p, uint32_t token, uint32_t taps, bool seed = true) {
        CHECK(p == pos++);
        auto& slot = kv[p % 128];
        auto& pool_row = pool[p % 4];
        const uint32_t h = (token + history * 71 + p) ^ (pool_row + slot * 17);
        history = (history << 8) | token;
        pool_row = h + 13;
        slot = h * 97;
        if (seed) draft[p % 128] = h + taps * 23;
        next = (slot ^ draft[p % 128]) % 127;
    }
    bool operator==(const State& b) const {
        return pos == b.pos && kv == b.kv && draft == b.draft && pool == b.pool && history == b.history && next == b.next;
    }
};
struct Capture : MockBackend {
    Capture() : MockBackend(3, 1ull << 26, [](const auto&) { return 0; }) {}
    bool computes() const override { return true; }
    State state[3];
    std::array<float, 48> inputs[3]{};
    uint32_t position[3]{}, scalar = 0, heads = 0;
    std::vector<uint32_t> widths;
    bool fail = false;
    unsigned trunk = 0, shallow = 0;
    bool upload(uint32_t t, uint64_t va, const void* src, size_t n, std::string*) override {
        if ((va == V && n == 16) || va == B) {
            CHECK(n <= sizeof inputs[t]);
            std::memcpy(inputs[t].data(), src, n);
        }
        if (va == P) { CHECK(n == 4); std::memcpy(&position[t], src, n); }
        return true;
    }
    bool download(uint32_t t, void* dst, uint64_t va, size_t n, std::string*) override {
        if (va == P + 2048) {
            CHECK(n >= 8 && t == 0);
            std::memset(dst, 0, n);
            std::memcpy(dst, &state[t].next, 4);
            return true;
        }
        CHECK(n == sizeof(IoBlock));
        IoBlock io{};
        io.next = int32_t(state[t].next);
        io.status = fail && t == 2 ? 1 : 0;
        std::memcpy(dst, &io, n);
        return true;
    }
    bool wait(uint32_t, std::string*) override { return true; }
    bool submit_token(uint32_t t, const std::vector<kfd::TokenLaunch>& ls,
                      const std::vector<uint8_t>&, std::string*) override {
        CHECK(ls.size() == trunk + 4 || ls.size() == trunk + 5);
        for (size_t i = 0; i < 4; ++i) CHECK(ls[trunk+i].kernel_object == 10 + i);
        if (ls.size() == trunk + 5) CHECK(ls.back().kernel_object == 15);
        if (!t) { ++scalar; heads += ls.size() == trunk + 5; }
        const uint32_t token = uint32_t(inputs[t][0]);
        state[t].row(position[t], token, token * (37 + 38 + 39));
        return true;
    }
    bool submit_batch_dispatches(uint32_t t, const std::vector<BatchDispatch>& ds, std::string*) override {
        // In the cone fixture a layer-0 position marker and L21..39
        // attention placeholders precede the seed. A shallow pass drops
        // at least one layer and must not emit any tap or draft store.
        size_t body = 0;
        while (body < ds.size() && ds[body].kernel_object >= 1000) ++body;
        if (body == ds.size()) {
            size_t i = 0;
            while (i < body && ds[i].kernel_object == 1000) {
                uint32_t p;
                std::memcpy(&p, ds[i].kernarg, 4);
                state[t].row(p, uint32_t(inputs[t][4*i]), 0, false);
                ++i;
            }
            CHECK(i && i <= 6 && body < i*trunk);
            if (!t) shallow += i;
            return true;
        }
        CHECK(ds.size() > body + 3 && ds.size() <= body + 15);
        const bool head = ds.back().kernel_object == 15;
        const bool undo = head && state[t].pos >= 128;
        const unsigned m = ds.size() - body - 3 - unsigned(head) - unsigned(undo);
        CHECK(body == m*trunk);
        if (head) {
            CHECK(m == 1 && ds.back().kernarg_bytes == sizeof(vjds41spec::HeadArgs));
            vjds41spec::HeadArgs h{};
            std::memcpy(&h, ds.back().kernarg, sizeof h);
            CHECK(h.out_next == P + 2048);
            if (!t) ++heads;
        } else if (!t) widths.push_back(m);
        uint32_t taps[12]{};
        for (unsigned j = 0; j < 3; ++j) {
            CHECK(ds[body+j].kernel_object == Tap && ds[body+j].grid_y == m);
            vjcompact::Tap a{};
            std::memcpy(&a, ds[body+j].kernarg, sizeof a);
            CHECK(a.x == B && a.y == B + 16 * (16 + t) + j * 4 && a.rows == m && a.y_stride == 3);
            for (unsigned i = 0; i < m; ++i) taps[i] += uint32_t(inputs[t][4*i]) * (37 + j);
        }
        // Only k=0 uses verify's rollback-capable writer at wrap.
        if (undo) CHECK(ds[body+3].kernel_object == 99);
        for (unsigned i = 0; i < m; ++i) {
            const auto& write = ds[body+3+unsigned(undo)+i];
            CHECK(write.kernel_object == 13);
            uint32_t p;
            std::memcpy(&p, write.kernarg, 4);
            state[t].row(p, uint32_t(inputs[t][4*i]), taps[i]);
        }
        return true;
    }
};

void check_seed_planner() {
    prefill::PromptSeedBatch plan{12, UINT32_MAX};
    plan.limit(256, 12, 193, true);
    plan.limit(192, 12, 256, true);
    CHECK(plan.width == 12 && plan.prefill == 192);
    for (bool final : {false, true}) {
        size_t left = 128;
        for (int i = 0; i < 10; ++i) { CHECK(plan.next(left, final) == 12); left -= 12; }
        CHECK(plan.next(left, final) == (final ? 7 : 8));
        CHECK(plan.next(1, final) == (final ? 0 : 1));
    }
    CHECK(plan.next(13, false) == 11 && plan.next(14, true) == 11);
    plan.limit(7, 9, 6, true);
    CHECK(plan.width == 7 && plan.prefill == 6);
    plan.limit(256, 12, 256, false);
    CHECK(!plan.next(128, true));

    // Real CED gaps, turns and the final one-row suffix after the stride cut.
    std::vector<int32_t> ids(4097, 4);
    ids[130] = prefix12g::kAssistant;
    ids[131] = prefix12g::kEos;
    ids[142] = prefix12g::kAssistant;
    prefill::CedSeedRun run;
    Replica::DsparkWindow w;
    size_t pos = 0;
    plan = {12, 193};
    for (unsigned target : {131,132,143,4096,4097}) {
        const size_t end = prefill::ds41_cone_end(ids.data(), ids.size(), pos, 4096);
        CHECK(end == target);
        while (pos < end) {
            const auto c = prefill::ds41_ced_chunk(end-pos, plan.prefill, true);
            if (c.layers < 40) { run.complete(c.layers); w = {}; pos += c.tokens; continue; }
            const bool last = pos + 1 == ids.size();
            const uint32_t m = last ? 1 : plan.next(end-pos, end == ids.size());
            CHECK(m && m <= 12 && pos + m <= end);
            w = w.committed(pos, m, ids[pos+m-1], last ? 7 : -1);
            pos += m;
            if (run.complete(40, m)) w = {uint32_t(pos), ids[pos-1], last ? 7 : -1};
            if (end == 131 || end == 4096) CHECK(bool(w.end) == (pos == end));
        }
        CHECK(w.end == pos && w.ready(pos) == (pos == ids.size()));
    }
    run.complete(39);
    CHECK(!run.complete(40, 125) && run.complete(40, 7) && !run.complete(40, 1));
    CHECK(!w.committed(w.end + 1, 7, 4, 8).end);
}
} // namespace

struct Ds41PrefillSafetyTest {
    static State run(const std::vector<int32_t>& ids, bool enabled, unsigned cap = 12,
                     bool missing = false, bool fail = false, bool cone = false, bool cancel = false, bool m1 = false) {
        ::setenv("VJ_DS41_VERIFY_COMPACT_SEED", m1 ? "1" : "0", 1);
        if (enabled) ::setenv("VJ_DS41_PROMPT_SEED_BATCH", "1", 1);
        else ::unsetenv("VJ_DS41_PROMPT_SEED_BATCH");
        VmEngine e;
        auto be = std::make_shared<Capture>();
        e.be_ = be;
        e.opt_.ctx = 8192;
        be->fail = fail;
        const unsigned trunk = be->trunk = cone ? 20 : 0;
        ::setenv("VJ_DS41_PREFILL_CED_CONE", cone ? "1" : "0", 1);
        char tmp[] = "seed-XXXXXX";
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
            s.batch_M = 16 + t; s.hybrid_verify_rows = t == 1 ? cap : 12;
            s.dspark_ids.push_back(P + 256);
            s.io = P + 512; s.fb_bar_va = P + 1024;
            if (m1) { s.batch_toks_va = P + 2048; s.head_sharded = true; }
            s.values = s.hc_va = V; s.values_bytes = 64; s.batch_values = B;
            s.ds41_prefill = cone; s.ds41_prefill_max_M = cone ? (t == 2 ? 6 : 16) : 0;
            s.body_op_end = {trunk+5}; s.prog_host.resize(trunk+6);
            s.ds41_verify_layout.bytes_per_token = 64;
            s.ds41_verify_layout.external = {{V,16,0}};
            s.ds41_verify_layout.launches.resize(trunk+6);
            if (!missing || t != 2) s.ds41_verify_k[vjcompact::tap] = Tap;
            s.ds41_undo[trunk+3] = {P+4096, P+8192, 128, 4};
            s.batch_k.memcpy_u32 = 99;
            s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
            for (unsigned i = 0; i < trunk; ++i) {
                if (!t) {
                    auto& l = e.plan_.launches.emplace_back();
                    l.kernel = vmplan::Kernel::Ds41CsaAttn;
                    l.layer = i ? int(i + 20) : 0;
                    l.attrs["kv_src"] = 0;
                }
                s.op_launch.push_back(i);
                auto& sd = s.standalone.emplace_back();
                sd.launch = i; sd.kernel_object = 1000+i; sd.kernarg_va = P;
                sd.grid_x = sd.wg_x = 256; sd.bar0_epoch_off = UINT32_MAX;
                sd.kernarg_bytes = 4;
                s.standalone_args->emplace_back(4);
                auto& tl = s.launches.emplace_back();
                tl.kernel_object = sd.kernel_object; tl.bar0_epoch_off = UINT32_MAX;
            }
            if (trunk) s.pos_patches.push_back({0,0,0,1});
            for (unsigned j = 0; j < 6; ++j) {
                if (!t) {
                    auto& l = e.plan_.launches.emplace_back();
                    l.kernel = j == 3 ? vmplan::Kernel::Ds41KvRing : vmplan::Kernel::Ds41Aux;
                    l.layer = j == 5 ? -1 : j < 3 ? 37 + int(j) : 40;
                    l.tag = j < 3 ? "mtp_main_tap" : j == 3 ? vmds41::kTagRingWrite : j == 4 ? "draft" : vmds41::kTagHead;
                    if (j == 3) l.attrs["verify_seed"] = 1;
                    if (j == 4) l.attrs["draft_only"] = 1;
                }
                s.op_launch.push_back(trunk+j);
                auto& sd = s.standalone.emplace_back();
                sd.launch = trunk+j; sd.kernel_object = 10+j; sd.kernarg_va = P;
                sd.grid_x = sd.wg_x = 256; sd.bar0_epoch_off = UINT32_MAX;
                sd.kernarg_bytes = j < 3 ? 32 : m1 && j == 5 ? sizeof(vjds41spec::HeadArgs) : 4;
                auto& args = s.standalone_args->emplace_back(sd.kernarg_bytes);
                if (j < 3) {
                    sd.symbol = "vj_ds41_hc_pre";
                    vjcompact::Tap a{V, P+32, V+16+4*j, 1, 1, 0, 0};
                    std::memcpy(args.data(), &a, 32);
                    s.ds41_verify_layout.launches[trunk+j] = {{V,16,0}, {V+16,12,16}};
                }
                auto& tl = s.launches.emplace_back();
                tl.kernel_object = sd.kernel_object; tl.bar0_epoch_off = UINT32_MAX;
            }
            s.kernarg_host.resize((trunk+6)*kKernargBytes);
            s.pos_patches.push_back({trunk+3,0,0,1});
        }
        uint32_t pos = 0;
        int32_t next = -1;
        std::string why;
        const bool ok = e.prefill_batch(r, ids, &pos, &next, &why, false, nullptr,
                                        [&] { return cancel && pos > 0; }, m1);
        if (cancel) {
            CHECK(!ok && why.empty() && pos == (enabled ? cap : 1) && be->heads == 0);
            CHECK(be->state[0].pos == pos && be->state[0] == be->state[1] && be->state[1] == be->state[2]);
            return {};
        }
        if (!ok && !fail) std::fprintf(stderr, "%s\n", why.c_str());
        if (fail) { CHECK(!ok && !r.dspark_window.end && !pos); return {}; }
        CHECK(ok && pos == ids.size() && be->state[0].pos == pos);
        CHECK(be->heads == 1 && be->state[0] == be->state[1] && be->state[0] == be->state[2]);
        CHECK(r.dspark_window.ready(pos) && r.dspark_window.consumed == ids.back());
        CHECK(r.dspark_window.predicted == next && next == int32_t(be->state[0].next));
        if (enabled && !missing) {
            CHECK(be->scalar == (m1 ? 0u : 1u));
            if (m1) CHECK(r.last_verify_batched && r.last_verify_row == 0);
            for (auto m : be->widths) CHECK(m && m <= cap);
            if (ids.size() == 128 && cap == 12) CHECK(be->widths.size() == 11 && be->widths.back() == 7);
            if (ids.size() == 129 && cap == 12 && !cone) CHECK(be->widths.size() == 11 && be->widths.back() == 8);
            if (cone && ids.size() == 4097) {
                CHECK(be->shallow == 4096 - 128);
                CHECK(be->widths.size() == 11 && be->widths.back() == 8);
            }
        } else CHECK(be->widths.empty() && be->scalar == ids.size());
        return be->state[0];
    }
};
} // namespace vegajet::vmengine

int main() {
    using namespace vegajet;
    using namespace vegajet::vmengine;
    check_seed_planner();
    for (auto n : lengths) {
        std::vector<int32_t> ids(n);
        for (unsigned i = 0; i < n; ++i) ids[i] = 2 + i*31 % 113;
        auto reference = Ds41PrefillSafetyTest::run(ids, false);
        CHECK(reference == Ds41PrefillSafetyTest::run(ids, true));
        CHECK(reference == Ds41PrefillSafetyTest::run(ids, true, 12, false, false, false, false, true));
        CHECK(reference == Ds41PrefillSafetyTest::run(ids, true, 12, false, false, true));
        auto narrow = Ds41PrefillSafetyTest::run(ids, true, 7);
        CHECK(reference == narrow);
        narrow.draft[(n-1)%128] ^= 1;
        CHECK(!(reference == narrow));
    }
    std::vector<int32_t> turns(257, 16);
    turns[0] = turns[1] = turns[14] = turns[236] = prefix12g::kAssistant;
    const auto ref = Ds41PrefillSafetyTest::run(turns, false);
    for (unsigned cap : {2,6,7,12}) CHECK(ref == Ds41PrefillSafetyTest::run(turns, true, cap));
    CHECK(ref == Ds41PrefillSafetyTest::run(turns, true, 12, false, false, true));
    CHECK(ref == Ds41PrefillSafetyTest::run(turns, true, 12, true));
    Ds41PrefillSafetyTest::run(turns, true, 12, false, true);
    for (bool batch : {false, true})
        Ds41PrefillSafetyTest::run(std::vector<int32_t>(129, 16), batch, 12, false, false, false, true);
    std::puts("PromptSeedBatch: CPU scalar/batch state and schedule parity OK");
}
