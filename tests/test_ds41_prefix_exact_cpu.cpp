// CPU only: real VmEngine prefill/restore and scalar step, three simulated ranks.
#include "core/dfly2_drafter.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/vm_engine.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

namespace vegajet::vmengine {
namespace {
using namespace prefix12g;
constexpr uint64_t V = 0x100000, P = 0x300000, KV = P + 4096;
struct Image {
    uint32_t kv[128]{}, draft[128]{}, hidden = 0;
    int32_t row(uint32_t pos, uint32_t token) {
        const uint32_t i = pos % 128, prev = (pos + 127) % 128;
        kv[i] = 71 * kv[prev] + token + pos;
        draft[i] = 31 * draft[prev] ^ kv[i];
        hidden = kv[i] + draft[i];
        return int32_t(hidden % 127);
    }
};
struct Cpu : MockBackend {
    Cpu() : MockBackend(3, 1ull << 26, [](const auto&) { return 0; }) {}
    bool computes() const override { return true; }
    Image state[3]{};
    float input[3]{};
    uint32_t pos[3]{}, steps = 0;
    int32_t next[3]{};
    bool corrupt = false;
    int fault_rank = -1;
    bool upload(uint32_t t, uint64_t va, const void* src, size_t n, std::string*) override {
        if (va == KV) {
            CHECK(n == sizeof(Image));
            std::memcpy(&state[t], src, n);
            if (t == 2 && corrupt) { state[t].hidden ^= 1; corrupt = false; }
        } else if (va == V && n == 16) std::memcpy(&input[t], src, 4);
        else if (va == P) { CHECK(n == 4); std::memcpy(&pos[t], src, 4); }
        return true;
    }
    bool download(uint32_t t, void* dst, uint64_t va, size_t n, std::string*) override {
        if (va == KV) {
            CHECK(n == sizeof(Image));
            std::memcpy(dst, &state[t], n);
        } else {
            CHECK(n == sizeof(IoBlock));
            IoBlock io{};
            io.next = next[t];
            if (steps && int(t) == fault_rank) io.next ^= 1;
            std::memcpy(dst, &io, n);
        }
        return true;
    }
    bool wait(uint32_t, std::string*) override { return true; }
    bool submit_token(uint32_t t, const std::vector<kfd::TokenLaunch>&,
                      const std::vector<uint8_t>&, std::string*) override {
        if (!t) ++steps;
        next[t] = state[t].row(pos[t], uint32_t(input[t]));
        return true;
    }
};
}  // namespace

struct Ds41PrefillSafetyTest {
    static void run() {
        ::unsetenv("VJ_DS41_PROMPT_SEED_BATCH");
        ::setenv("VJ_PREFIX_CACHE_RANK_CHECK", "1", 1);
        ::setenv("VJ_PREFIX_CACHE_VERIFY_RESTORE", "1", 1);
        ::setenv("VJ_DS41_TTFT_ZERO_COPY", "1", 1);
        VmEngine e;
        auto be = std::make_shared<Cpu>();
        e.be_ = be;
        e.opt_.ctx = 512;
        char tmp[] = "exact-XXXXXX";
        e.emb_fd_ = ::mkstemp(tmp);
        CHECK(e.emb_fd_ >= 0);
        ::unlink(tmp);
        float emb[128];
        for (unsigned i = 0; i < 128; ++i) emb[i] = float(i);
        CHECK(::write(e.emb_fd_, emb, sizeof emb) == sizeof emb);
        e.emb_cols_ = 1; e.emb_rows_ = 128; e.emb_rb_ = 4; e.emb_type_ = 0; e.plan_hc_ = 4;
        e.plan_.n_layers = 40;
        Replica r;
        r.ranks = {0, 1, 2}; r.st.resize(3);
        for (auto& s : r.st) {
            s.ds41_verify = s.hy4_hybrid = true;
            s.dspark_ids.push_back(P + 256);
            s.io = P + 512; s.fb_bar_va = P + 1024;
            s.values = s.hc_va = V; s.values_bytes = 64;
            s.prefix_kv_regions.push_back({KV, sizeof(Image), 0, 1, 0, 128, 0});
            s.body_op_end = {5}; s.prog_host.resize(6);
            s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
            for (unsigned j = 0; j < 6; ++j) {
                if (&s == &r.st[0]) {
                    auto& l = e.plan_.launches.emplace_back();
                    l.kernel = j == 3 ? vmplan::Kernel::Ds41KvRing : vmplan::Kernel::Ds41Aux;
                    l.layer = j == 5 ? -1 : j < 3 ? 37 + int(j) : 40;
                    l.tag = j < 3 ? "mtp_main_tap" : j == 3 ? vmds41::kTagRingWrite : j == 4 ? "draft" : vmds41::kTagHead;
                    if (j == 3) l.attrs["verify_seed"] = 1;
                    if (j == 4) l.attrs["draft_only"] = 1;
                }
                s.op_launch.push_back(j);
                auto& sd = s.standalone.emplace_back();
                sd.launch = j; sd.kernel_object = 10+j; sd.kernarg_va = P;
                sd.grid_x = sd.wg_x = 256; sd.bar0_epoch_off = UINT32_MAX;
                sd.kernarg_bytes = 4;
                s.standalone_args->emplace_back(4);
                auto& tl = s.launches.emplace_back();
                tl.kernel_object = sd.kernel_object; tl.bar0_epoch_off = UINT32_MAX;
            }
            s.kernarg_host.resize(6*kKernargBytes);
            s.pos_patches.push_back({3,0,0,1});
        }
        Layout layout;
        layout.regions.push_back({RegionKind::Window, 0, 1, 0, 128, sizeof(Image)});
        const auto fp = layout.fingerprint();
        const auto greedy = exact_policy("1", 0, false, false, "model", fp, false);
        CHECK(greedy && !exact_policy(nullptr, 0, false, false, "model", fp, false));
        CHECK(!exact_policy("true", 0, false, false, "model", fp, false));
        char dir[] = "spill-XXXXXX";
        CHECK(::mkdtemp(dir));
        PersistOptions po;
        po.disk_free_reserve_bytes = 0;
        po.namespace_tag = "model";
        auto open = [&] { e.prefix_cache_ = std::make_unique<PrefixCache>(layout, 1 << 20, dir, po); };
        open();
        e.prefix_cache_on_ = true;
        std::string why;
        auto check = [&](const std::vector<int32_t>& ids, uint64_t policy, unsigned expected_steps) {
            for (auto& state : be->state) state = {};
            be->steps = 0;
            uint32_t pos = 0, reused = 0;
            int32_t next = -1;
            if (!e.prefill_batch(r, ids, &pos, &next, &why, false, &reused, {}, false, policy)) {
                std::fprintf(stderr, "%s\n", why.c_str());
                CHECK(false);
            }
            CHECK(pos == ids.size() && be->steps == expected_steps && reused + expected_steps == pos);
            CHECK(r.dspark_window.ready(pos) && r.dspark_window.consumed == ids.back());
            CHECK(r.dspark_window.predicted == next && !r.last_verify_batched);
            if (!expected_steps) CHECK(r.history == ids);
            Image ref;
            int32_t token = -1;
            for (unsigned p = 0; p < ids.size(); ++p) token = ref.row(p, ids[p]);
            for (unsigned i = 0; i < 9; ++i) {
                CHECK(next == token);
                for (const auto& state : be->state) CHECK(!std::memcmp(&state, &ref, sizeof ref));
                token = ref.row(pos, token);
                CHECK(e.step(r, next, pos++, &next, &why, true, true));
            }
        };
        // R1: a successful rank-0 transfer flips 18 to another valid ID, 19.
        // A peer-only fault must veto admission even when the caller got 18.
        for (int fault : {0, 1, 2}) {
            e.prefix_cache_->clear();
            for (auto& state : be->state) state = {};
            be->steps = 0;
            be->fault_rank = fault;
            uint32_t pos = 0, reused = 0;
            int32_t next = -1;
            CHECK(e.prefill_batch(r, {9}, &pos, &next, &why, false, &reused, {}, false, greedy));
            CHECK(be->steps == 1 && !reused && next == (fault == 0 ? 19 : 18));
            for (int32_t winner : be->next) CHECK(winner == 18);
            be->fault_rank = -1;
            check({9}, greedy, 1);  // healthy request MUST recompute
            check({9}, greedy, 0);
        }
        std::puts("TP3 valid-ID one-bit faults on ranks 0/1/2 rejected");
        e.prefix_cache_->clear();
        check({9}, greedy, 1);
        check({9}, greedy, 0);
        std::vector<int32_t> ids(30, 17);
        check(ids, greedy, 30);
        ids.push_back(4);
        check(ids, greedy, 1);  // partial
        check(ids, greedy, 0);
        check(ids, 0, 1);
        check(ids, exact_policy("1", 1, false, false, "model", fp, false), 1);
        check(ids, exact_policy("1", 0, true, false, "model", fp, false), 1);
        check(ids, exact_policy("1", 0, false, true, "model", fp, false), 1);
        be->corrupt = true;
        check(ids, greedy, 1);  // lost rank-2 write: retry without exact admission
        CHECK(e.prefix_cache_->stats().restore_verify_failures == 1);
        check(ids, exact_policy("1", 0, false, false, "other", fp, false), 1);
        check(ids, exact_policy("1", 0, false, false, "model", fp+1, false), 1);
        check(ids, exact_policy("1", 0, false, false, "model", fp, true), 1);
        ids.back() = 5;
        check(ids, greedy, 1);  // changed suffix, same length
        check(ids, greedy, 0);
        ids.resize(128, 3);
        check(ids, 0, 97);  // write a legacy v2 aligned checkpoint without a prediction
        e.prefix_cache_->flush();
        e.prefix_cache_.reset();  // release the namespace lock before reopening
        open();
        CHECK(e.prefix_cache_->stats().loaded_records >= 2);
        check(ids, greedy, 1);
        check(ids, greedy, 0);
        // A pre-existing late decode checkpoint must not shadow the new prediction.
        ids.push_back(13);
        auto io = e.prefix_cache_io(r);
        for (auto& state : be->state) {
            state = {};
            for (unsigned p = 0; p < ids.size(); ++p) state.row(p, ids[p]);
        }
        e.prefix_cache_->clear();
        CHECK(e.prefix_cache_->save_committed(ids.data(), ids.size(), io, kAnchorDsparkSeeded, &why));
        check(ids, greedy, 1);
        check(ids, greedy, 0);
        CHECK(e.prefix_cache_->check_invariants());
        e.prefix_cache_.reset();
        std::filesystem::remove_all(dir);
    }
};
}  // namespace vegajet::vmengine

int main() {
    vegajet::vmengine::Ds41PrefillSafetyTest::run();
    std::puts("DS41 exact prefix: TP3 state, token continuation, replay and v2 reload OK");
}
