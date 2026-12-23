// SPDX-License-Identifier: AGPL-3.0-only
// Exercise the real key builder and scalar-to-batched target projection, not just ABI packers.
#undef NDEBUG
#include "core/ds41_dispatch_hot.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_head_shortlist.hpp"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <cstdio>

using namespace vegajet;
using namespace vegajet::vmengine;
namespace hot = vegajet::vmengine::ds41hot;
namespace sl = vjds41headsl;

int main() {
    const char* flags[] = {"VJ_DS41_TTFT_ZERO_COPY", "VJ_DS41_SHARED_COMBINE_FUSED",
        "VJ_DS41_LMHEAD_SHORTLIST_FAST", "VJ_DS41_MLA_DECODE_FUSED", "VJ_DS41_DENSE_TRUNK_FUSED",
        "VJ_DS41_ENGRAM_DEEP_PREFETCH", "VJ_DS41_BAR0_AR_OVERLAP", "VJ_DS41_MTP_PHRASE_SLOTS",
        "VJ_DS41_MULTISLOT_BATCH_OPT", "VJ_DS41_RESTORE_COALESCE", "VJ_DS41_VERIFY_TRUNK_MEGA_POST_ONLY"};
    setenv("VJ_DS41_MULTI_SLOT", "1", 1);
    unsetenv("VJ_DS41_VERIFY_TRUNK_MEGA");
    unsetenv("VJ_DS41_VERIFY_TRUNK_MEGA_NO_PRE");
    std::vector<RankState> ranks(3);
    vmplan::TokenPlan plan{};
    auto key = [&] { return hot::ds41_template_key(plan, ranks[0], 12, 0, 1, false, false, false,
        false, false, false, false, false, false, false, false, false, false); };
    for (auto f : flags) unsetenv(f);
    const auto stock = key();
    std::vector<Ds41VerifyTemplateCache::Key> keys;
    for (unsigned mask = 0; mask < (1u << std::size(flags)); ++mask) {
        for (unsigned i = 0; i < std::size(flags); ++i) setenv(flags[i], (mask >> i) & 1 ? "1" : "0", 1);
        auto k = key();
        if (!mask) assert(stock == k);
        for (const auto& seen : keys) assert(!(k == seen));
        keys.push_back(k);
    }
    for (unsigned t = 0; t < 3; ++t) {
        auto& s = ranks[t];
        s.flag = 0x10000000 + t * 0x100000;
        s.argmax_flag_va = s.flag + 0x1000;
    }
    for (unsigned t = 0; t < 3; ++t) {
        auto& s = ranks[t];
        vmds41::HeadIn in{};
        in.x = 0x10000; in.x_bytes = 20480; in.dim = 5120; in.rows = 43093;
        in.w = 0x20000; in.ws = 0x30000; in.bar = 0x40000; in.epoch = 7; in.tp_n = 3; in.me = t;
        in.out_next = 0x50000; in.status = 0x60000; in.part = 0x70000; in.part_bytes = 360 * 8;
        for (unsigned r = 0; r < 3; ++r) {
            in.peer_flag[r] = ranks[r].argmax_flag_va;
            in.peer_pair[r] = ranks[r].flag + 0x2000;
        }
        vmling::Dispatch d{};
        assert(vmds41::pack_head(in, &d, nullptr));
        auto& sd = s.standalone.emplace_back();
        sd.symbol = d.symbol; sd.bar0_tropical = 1; sd.kernarg_bytes = d.kernarg_bytes;
        s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>(1,d.args);
        s.ds41_verify_layout.launches.push_back({{in.x,20480,0}});
        s.batch_M = 12; s.batch_toks_va = 0x80000; s.batch_values = 0x90000;
        s.ds41_head_batch_bar = 0xA0000; s.ds41_head_batch_part = 0xB0000;
        s.ds41_head_batch_activation = 0xC0000; s.ds41_head_batch_cus = 60;
        s.ds41_verify_k[vjds41headbatch::kPrepSymbol] = 123;
        s.ds41_verify_k[sl::kM12Symbol] = 456;
        std::vector<vmling::VerifyStep> steps;
        assert(hot::ds41_head_batch_steps(plan, ranks, t, 0, 12, steps));
        assert(steps.size() == 2 && steps.back().kernel_object == 456 && steps.back().grid_x == 300*256);
        assert(steps.back().bar0_tropical && steps.back().system_collective);
        (*s.standalone_args)[0][offsetof(sl::SingleArgs, row_ids)] = 1;
        steps.clear();
        assert(!hot::ds41_head_batch_steps(plan, ranks, t, 0, 12, steps) && steps.empty());
    }
    std::puts("PASS: 2048 unique RC2/RC1 flag keys, TP3 M12 target head promotion and restricted-row rejection");
}
