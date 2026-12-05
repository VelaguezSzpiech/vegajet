// SPDX-License-Identifier: AGPL-3.0-only
// core/hot_cluster: zero-flag hot-tensor VA clustering, CPU only (fake arena VA, no device access).
//   * hot set chosen by per-token read rate: every dense tensor of a qwen4exp-shaped model before any routed
//     expert, packed contiguously from offset 0 into 5 x 512 MiB, 4 KiB aligned, deterministic order;
//   * a tensor too large for the hot tier is cold, and smaller colder tensors still fill the remaining space;
//   * applied to KfdArena: HOT allocations land exactly at the planned offsets inside the first 5 BO chunks, the
//     tier boundary is a chunk boundary, COLD allocations go above it; a non-empty arena is refused untouched.
#include "core/hot_cluster.hpp"
#include "core/kfd_runtime.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace vegajet;
constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

kfd::KfdArena make_arena(uint64_t bytes) {
    kfd::KfdArena a;
    a.slab.va = 0x0000100000000000ull;
    a.slab.size = bytes;
    uint64_t off = 0;
    for (uint64_t c : kfd::arena_chunk_sizes(bytes)) {
        kfd::KfdBuffer b;
        b.va = a.slab.va + off;
        b.size = c;
        a.chunks.push_back(b);
        off += c;
    }
    return a;
}

}  // namespace

int main() {
    // A TP=3 shard of a 48-layer hybrid MoE: per layer ~40 MiB dense (attention / GDN, shared expert, router, HC),
    // routed experts 512 x top-10 -> 10/512 of their bytes per token; LM head and norms read in full.
    std::vector<hotva::Candidate> c;
    for (int L = 0; L < 48; ++L) {
        c.push_back({"blk." + std::to_string(L) + ".mixer", 34 * MiB, 1.0});
        c.push_back({"blk." + std::to_string(L) + ".shared_expert", 5 * MiB, 1.0});
        c.push_back({"blk." + std::to_string(L) + ".norm", 16 * 1024, 1.0});
        c.push_back({"blk." + std::to_string(L) + ".experts", 280 * MiB, 10.0 / 512.0});
    }
    c.push_back({"output", 400 * MiB, 1.0});
    c.push_back({"token_embd", 400 * MiB, 1.0 / 248320.0});
    c.push_back({"giant_dense", 3 * GiB, 1.0});  // larger than the hot tier: must stay cold
    const auto p = hotva::plan_hot_cluster(c);
    check(p.chunks == 5 && p.chunk_bytes == 512 * MiB, "default hot tier is 5 x 512 MiB");
    bool dense_hot = true, experts_cold = true, ordered = true, aligned = true, inside = true;
    std::vector<std::string> hot_names;
    for (const auto& h : p.hot) hot_names.push_back(h.name);
    auto is_hot = [&](const std::string& n) {
        for (const auto& h : hot_names)
            if (h == n) return true;
        return false;
    };
    for (int L = 0; L < 48; ++L) {
        dense_hot = dense_hot && is_hot("blk." + std::to_string(L) + ".mixer") && is_hot("blk." + std::to_string(L) + ".shared_expert") &&
                    is_hot("blk." + std::to_string(L) + ".norm");
    }
    bool seen_expert = false;
    for (const auto& h : p.hot) {
        // a routed expert may only fill space left after every always-read tensor
        const bool expert = h.name.find("experts") != std::string::npos;
        if (expert) seen_expert = true;
        else if (seen_expert && h.name != "token_embd") experts_cold = false;
        aligned = aligned && h.offset % 4096 == 0;
        inside = inside && h.offset + h.bytes <= 5 * 512 * MiB;
    }
    for (size_t i = 1; i < p.hot.size(); ++i) ordered = ordered && p.hot[i].offset >= p.hot[i - 1].offset + p.hot[i - 1].bytes;
    check(dense_hot && is_hot("output"), "every per-token dense tensor and the LM head are hot");
    check(experts_cold && !is_hot("giant_dense"),
          "routed experts only fill the space left after the always-read tensors; the oversized tensor stays cold");
    check(ordered && aligned && inside, "hot tensors are contiguous, 4 KiB aligned and inside the 2.5 GiB tier");
    check(p.hot.front().name == "output", "highest read rate then largest first");
    {  // the share is exactly the read bytes of the hot set over all read bytes
        double tot = 0, hot = 0;
        for (const auto& t : c) {
            tot += t.reads_per_token * double(t.bytes);
            if (is_hot(t.name)) hot += t.reads_per_token * double(t.bytes);
        }
        check(std::fabs(p.hot_read_share - hot / tot) < 1e-12, "the reported read share is exact");
        // without the 3 GiB tensor that cannot fit, the hot tier serves nearly all per-token reads
        check((hot / (tot - 3.0 * GiB)) > 0.85, "the hot tier serves > 85% of the reads of everything that could fit");
    }
    std::printf("hot cluster: %zu tensors, %.2f GiB of %.2f GiB, %.1f%% of per-token reads\n", p.hot.size(),
                double(p.hot_bytes) / GiB, 2.5, 100.0 * p.hot_read_share);
    // deterministic
    const auto p2 = hotva::plan_hot_cluster(c);
    bool same = p2.hot.size() == p.hot.size();
    for (size_t i = 0; same && i < p.hot.size(); ++i) same = p.hot[i].name == p2.hot[i].name && p.hot[i].offset == p2.hot[i].offset;
    check(same, "the plan is deterministic");

    // apply to an arena
    kfd::KfdArena a = make_arena(30 * GiB);
    std::string why;
    check(hotva::apply_hot_cluster(a, p, &why), "the plan applies: " + why);
    check(a.tiered() && a.hot_limit == 5 * 512 * MiB && a.hot_limit % kfd::kArenaChunkBytes == 0,
          "the tier boundary is the end of the fifth BO chunk");
    check(a.hot_used() == p.hot_bytes && a.hot_spill_bytes == 0, "every hot tensor landed in the hot tier");
    const uint64_t cold = a.alloc(280 * MiB, 4096, kfd::Tier::COLD);
    check(cold >= a.slab.va + a.hot_limit, "cold allocations go above the hot tier");
    kfd::KfdArena used = make_arena(30 * GiB);
    used.alloc(MiB, 4096);
    check(!hotva::apply_hot_cluster(used, p, &why) && !used.tiered(), "a non-empty arena is refused and left untiered");
    if (failures) {
        std::printf("test_hot_cluster: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_hot_cluster: all checks passed\n");
    return 0;
}
