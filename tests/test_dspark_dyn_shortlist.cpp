// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU test for VJ_DS41_DSPARK_DYN_SHORTLIST=1:
//   * prompt-id injection on P_RAW / P_CODE / P_REPEAT (100% of prompt ids present after the plan)
//   * ids/inverse round-trip + exact 3-rank stripe balance (10944 / 10944 / 10880)
//   * protected ranges 0..258 and 128000..129279 never evicted
//   * replaced rows' lm_head code+scale bytes bit-identical to the full-vocabulary source head
//   * VJ_DS41_DSPARK_DYN_SHORTLIST=0 leaves the static shortlist untouched
//   * VEGAJET_DSPARK_SHORTLIST=0 leaves the full-vocabulary draft head path armed (no shortlist object)
#include "core/dspark_dyn_shortlist.hpp"
#include "ops/kernels/vj_dspark_straight_abi.hpp"
#include "ops/kernels/vj_dspark_ultra_v2.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <unistd.h>
#include <vector>

using namespace vegajet;

static int fails = 0;
static int checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

// Prompts from w86_nvme_restart_check.py / w84_live_bench.py, tokenized with the real DS4.1 tokenizer.json
// (sha256 c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b, add_special_tokens=False).
const std::vector<int32_t> kPRaw = {
    65106, 270, 17055, 50284, 5573, 90568, 34824, 305, 3939, 40710,
    2041, 31862, 3165, 611, 2041, 66654, 305, 50431, 121711, 16,
};
const std::vector<int32_t> kPCode = {
    21750, 260, 6219, 14, 21418, 38593, 345, 3312, 397, 10896,
    13697, 4031, 7799, 34825, 4031, 46477, 264, 11592, 17437, 15605,
    1312, 418, 2333, 9934, 15171, 7768, 14, 23809, 15873, 18953,
    14, 305, 24939, 80451, 18723, 1219, 16, 52480, 3047, 113091,
    14, 3047, 102626, 14, 305, 3701, 4836, 16,
};
const std::vector<int32_t> kPRepeat = {
    94973, 270, 2502, 26639, 37913, 11231, 97509, 223, 26, 2734,
    418, 35133, 288, 4099, 223, 19, 426, 26, 1137, 24313,
    329, 3362, 223, 19, 14, 582, 26707, 3362, 582, 88435,
    1587, 319, 2417, 85, 3286, 1760, 582, 19027, 3362, 582,
    43834, 1760, 582, 32213, 3362, 764, 18, 14, 223, 19,
    14, 223, 20, 3031, 582, 59768, 3362, 582, 32511, 2452,
    2641, 56465, 1760, 582, 24364, 15810, 686, 3362, 223, 1059,
    16, 20, 1778, 24313, 329, 3362, 223, 20, 14, 582,
    26707, 3362, 582, 88435, 1587, 319, 2417, 85, 3286, 1760,
    582, 19027, 3362, 582, 43834, 1760, 582, 32213, 3362, 764,
    18, 14, 223, 19, 14, 223, 20, 3031, 582, 59768,
    3362, 582, 32511, 2452, 2641, 56465, 1760, 582, 24364, 15810,
    686, 3362, 223, 1059, 16, 20, 1778,
};

const char* table_path(int argc, char** argv) {
    if (argc > 1) return argv[1];
    return "tests/data/dspark_shortlist_32k.bin";
}

// Synthetic full-vocabulary lm_head planes in the engine's compact-head layout: each row is code_rb + scale_rb
// bytes, split across the three target rank shards. Bytes are a function of the row id so any row mismatch is
// immediately visible (and exact row copies are verified bit-for-bit).
void fill_full_head(uint32_t vocab, uint32_t code_rb, uint32_t scale_rb, std::vector<uint8_t>* full_codes,
                    std::vector<uint8_t>* full_scales) {
    full_codes->resize(static_cast<size_t>(vocab) * code_rb);
    full_scales->resize(static_cast<size_t>(vocab) * scale_rb);
    for (uint32_t id = 0; id < vocab; ++id) {
        for (uint32_t j = 0; j < code_rb; ++j)
            (*full_codes)[static_cast<size_t>(id) * code_rb + j] =
                static_cast<uint8_t>((id * 131u + j * 17u + 0x5Au) & 0xFFu);
        for (uint32_t j = 0; j < scale_rb; ++j)
            (*full_scales)[static_cast<size_t>(id) * scale_rb + j] =
                static_cast<uint8_t>((id * 29u + j * 7u + 0xA5u) & 0xFFu);
    }
}

std::vector<dspark::RowPlane> split_planes(const std::vector<uint8_t>& bytes, uint64_t row_bytes,
                                           const std::vector<std::pair<uint32_t, uint32_t>>& ranges) {
    std::vector<dspark::RowPlane> out;
    uint64_t covered = 0;
    for (const auto& r : ranges) {
        if (r.first != covered || !r.second) continue;
        out.push_back({r.first, r.second, bytes.data() + r.first * row_bytes, r.second * row_bytes});
        covered = r.first + r.second;
    }
    return out;
}

// Build the static compact per-rank head bytes from the base shortlist (what setup_replica uploads initially).
void build_compact_base(const dspark::Shortlist& base, const std::vector<dspark::RowPlane>& code_planes,
                        const std::vector<dspark::RowPlane>& scale_planes, uint32_t code_rb, uint32_t scale_rb,
                        std::vector<std::vector<uint8_t>>* codes, std::vector<std::vector<uint8_t>>* scales) {
    codes->assign(base.n_ranks, {});
    scales->assign(base.n_ranks, {});
    for (uint32_t r = 0; r < base.n_ranks; ++r) {
        const uint32_t rows = base.rank_count[r];
        (*codes)[r].assign(static_cast<size_t>(rows) * code_rb, 0u);
        (*scales)[r].assign(static_cast<size_t>(rows) * scale_rb, 0u);
        CHECK(dspark::gather_plane(code_planes, base.rank_rows[r], code_rb, (*codes)[r].data(), (*codes)[r].size()));
        CHECK(dspark::gather_plane(scale_planes, base.rank_rows[r], scale_rb, (*scales)[r].data(), (*scales)[r].size()));
    }
}

void apply_updates(std::vector<std::vector<uint8_t>>* codes, std::vector<std::vector<uint8_t>>* scales,
                   uint32_t code_rb, uint32_t scale_rb, const std::vector<dspark::RowUpdate>& ups) {
    for (const auto& u : ups) {
        std::memcpy((*codes)[u.rank].data() + static_cast<size_t>(u.local_row) * code_rb, u.code.data(), code_rb);
        std::memcpy((*scales)[u.rank].data() + static_cast<size_t>(u.local_row) * scale_rb, u.scale.data(), scale_rb);
    }
}

bool prompt_covered(const dspark::DynPlan& plan, const std::vector<int32_t>& prompt) {
    for (int32_t t : prompt)
        if (t < 0 || static_cast<uint32_t>(t) >= plan.vocab || plan.inverse[static_cast<uint32_t>(t)] == 0xFFFFFFFFu)
            return false;
    return true;
}

uint32_t unique_count(const std::vector<int32_t>& v) {
    std::set<int32_t> s(v.begin(), v.end());
    return static_cast<uint32_t>(s.size());
}

}  // namespace

int main(int argc, char** argv) {
    const std::string path = table_path(argc, argv);
    dspark::Shortlist base;
    std::string why;
    if (!dspark::load(path, &base, &why)) { std::printf("load: %s\n", why.c_str()); return 1; }
    CHECK(base.n == 32768u && base.vocab == 129280u && base.n_ranks == 3u);
    CHECK(base.rank_count.size() == 3u && base.rank_count[0] == 10944u &&
          base.rank_count[1] == 10944u && base.rank_count[2] == 10880u);
    CHECK(base.rank_offset.size() == 3u && base.rank_offset[0] == 0u &&
          base.rank_offset[1] == 10944u && base.rank_offset[2] == 21888u);
    CHECK(dspark::balanced(base));
    CHECK(dspark::protected_id(0u) && dspark::protected_id(258u) && !dspark::protected_id(259u));
    CHECK(dspark::protected_id(128000u) && dspark::protected_id(129279u) && !dspark::protected_id(129280u));

    // --- (d) env gate: default off, explicit 0 untouched, explicit 1 enabled ---
    ::unsetenv(dspark::kDynEnvVar);
    CHECK(!dspark::dyn_config_from_env().enabled);
    ::setenv(dspark::kDynEnvVar, "0", 1);
    CHECK(!dspark::dyn_config_from_env().enabled);
    ::setenv(dspark::kDynEnvVar, "1", 1);
    const dspark::DynConfig on_cfg = dspark::dyn_config_from_env();
    CHECK(on_cfg.enabled && on_cfg.max_inject == dspark::kDynDefaultBudget);
    const dspark::DynConfig off_cfg = dspark::DynConfig{};
    CHECK(!off_cfg.enabled);

    // A restored suffix extends this replica's history. Replaying a suffix must not churn rows.
    {
        dspark::DynHistory h;
        dspark::DynConfig cfg{true, 2};
        const auto slots = dspark::eviction_slots(base);
        const auto original = base.ids;
        std::vector<uint8_t> present(base.vocab);
        for (auto id : base.ids) present[id] = 1;
        std::vector<int32_t> missing;
        for (uint32_t id = 259; id < 128000 && missing.size() < 4; ++id)
            if (!present[id]) missing.push_back(id);
        const int32_t a = missing.at(0), b = missing.at(1), c = missing.at(2), d = missing.at(3);
        std::vector<dspark::RowSwap> resident, delta;
        auto apply = [&](uint32_t pos, const std::vector<int32_t>& tokens) {
            dspark::DynPlan p;
            CHECK(h.plan(base, slots, resident, pos, tokens, cfg, &p, &delta, &why));
            CHECK(p.swaps.size() <= cfg.max_inject && h.retained.size() <= cfg.max_inject);
            for (const auto& sw : delta) {
                CHECK(present[sw.old_id] && !dspark::protected_id(sw.old_id));
                present[sw.old_id] = 0;
            }
            for (const auto& sw : delta) present[sw.new_id] = 1;
            resident = p.swaps;
        };
        apply(0, {a, a, int32_t(base.ids[slots[0]])});
        CHECK(delta.size() == 1 && delta.front().row == slots[1]);
        apply(129, {b, b});
        CHECK(present[a] && present[b] && delta.size() == 1 && delta.front().row == slots[2]);
        apply(131, {b});
        CHECK(delta.empty());
        for (int32_t id : {-1, int32_t(base.vocab), a, c}) h.observe(id, present, cfg);
        CHECK(h.pending.empty());
        const std::vector<int32_t> continued{a, a, int32_t(base.ids[slots[0]]), b, b, b, a, c, b};
        CHECK(h.resume_position(8, continued) == 8);
        CHECK(h.resume_position(9, continued) == 0);
        auto unrelated = continued;
        unrelated[7] = d;
        CHECK(h.resume_position(8, unrelated) == 0);
        apply(8, {continued.back()});
        CHECK(delta.empty() && h.sequence == continued && h.misses[c] == 1);
        h.observe(c, present, cfg);
        h.observe(c, present, cfg);
        CHECK(h.pending == std::vector<int32_t>{c});
        apply(140, {});
        CHECK(delta.size() == 1 && present[c] && present[b] && !present[a]);
        h.observe(d, present, cfg);
        apply(0, {1});
        CHECK(delta.size() == 2 && resident.empty() && h.pending.empty() && h.retained.empty());
        h.observe(d, present, cfg);
        CHECK(h.pending.empty());
        CHECK(base.ids == original);
        for (uint32_t id : base.ids) CHECK(present[id]);
        h.observe(d, present, off_cfg);
        CHECK(h.pending.empty());
        cfg.max_inject = 0;
        apply(1, {a, b});
        CHECK(delta.empty());
    }

    // A valid 32K table can omit every protected id and token 40000.
    {
        auto sparse = base;
        sparse.inverse.assign(base.vocab, UINT32_MAX);
        std::vector<uint8_t> present(base.vocab);
        for (uint32_t row = 0; row < sparse.n; ++row) {
            const uint32_t id = 259u + row;
            sparse.ids[row] = id;
            sparse.inverse[id] = row;
            present[id] = 1;
        }
        sparse.freq_order = sparse.ids;
        for (uint32_t rank = 0; rank < sparse.n_ranks; ++rank) {
            auto begin = sparse.ids.begin() + sparse.rank_offset[rank];
            sparse.rank_rows[rank].assign(begin, begin + sparse.rank_count[rank]);
        }
        CHECK(dspark::balanced(sparse));
        const auto slots = dspark::eviction_slots(sparse);
        dspark::DynHistory h;
        dspark::DynConfig cfg{true, 1};
        dspark::DynPlan p;
        std::vector<dspark::RowSwap> delta;
        // A shared prompt-end anchor must not import a miss from a discarded continuation.
        std::vector<int32_t> fork(128, 300);
        CHECK(present[300] && present[301] && !present[40000]);
        CHECK(h.plan(sparse, slots, {}, 0, fork, cfg, &p, &delta, &why));
        h.observe(40000, present, cfg);
        CHECK(h.misses.at(40000) == 1 && h.pending.empty());
        CHECK(h.resume_position(129, h.sequence) == 129);
        CHECK(h.resume_position(128, h.sequence) == 0);
        fork.push_back(301);
        auto direct = h;
        CHECK(direct.plan(sparse, slots, {}, 128, {301}, cfg, &p, &delta, &why));
        CHECK(direct.sequence == fork && direct.misses.empty() && delta.empty());
        const auto resume = h.resume_position(128, fork);
        CHECK(resume == 0);
        const std::vector<int32_t> suffix(fork.begin() + resume, fork.end());
        CHECK(h.plan(sparse, slots, {}, resume, suffix, cfg, &p, &delta, &why));
        CHECK(h.sequence == fork && h.misses.empty() && delta.empty());
        h.observe(40000, present, cfg);
        CHECK(h.pending.empty() && h.misses.at(40000) == 1);
        CHECK(h.plan(sparse, slots, {}, 129, {}, cfg, &p, &delta, &why));
        CHECK(delta.empty() && p.injected.empty());

        // A second control id must not displace the first, even if its victim is requested.
        CHECK(h.plan(sparse, slots, {}, 0, {128000}, cfg, &p, &delta, &why));
        CHECK(delta.size() == 1 && delta.front().new_id == 128000);
        const auto resident = p.swaps;
        const int32_t victim = delta.at(0).old_id;
        present[victim] = 0;
        present[128000] = 1;
        h.observe(129279, present, cfg);
        h.observe(129279, present, cfg);
        CHECK(h.pending == std::vector<int32_t>{129279});
        CHECK(h.plan(sparse, slots, resident, 3, {}, cfg, &p, &delta, &why));
        CHECK(delta.empty() && p.injected == std::vector<uint32_t>{128000});
        CHECK(p.dropped == std::vector<uint32_t>{129279});
        CHECK(h.plan(sparse, slots, resident, 3, {victim}, cfg, &p, &delta, &why));
        CHECK(delta.empty() && p.injected == std::vector<uint32_t>{128000});
        CHECK(p.prompt_newly_covered == 1);
        CHECK(h.plan(sparse, slots, resident, 0, {129279}, cfg, &p, &delta, &why));
        CHECK(delta.size() == 1 && delta.front().new_id == 129279);
    }

    // A disabled plan must be byte-for-byte the base layout.
    {
        dspark::DynPlan off_plan;
        CHECK(dspark::build_plan(base, kPRaw, off_cfg, &off_plan, &why));
        CHECK(off_plan.ids == base.ids);
        CHECK(off_plan.inverse == base.inverse);
        CHECK(off_plan.rank_rows == base.rank_rows);
        CHECK(off_plan.swaps.empty() && off_plan.injected.empty());
    }

    // --- prompt coverage and injection ---
    struct Case { const char* name; const std::vector<int32_t>* prompt; uint32_t expect_missing; };
    const Case cases[] = {
        {"P_RAW", &kPRaw, 6u},
        {"P_CODE", &kPCode, 2u},
        {"P_REPEAT", &kPRepeat, 0u},
    };
    // Synthetic full lm_head: 64 columns = 2 blocks of 32 (code_rb 64, scale_rb 4 -> 68 B/row).
    const uint32_t vocab = base.vocab, code_rb = 64u, scale_rb = 4u;
    std::vector<uint8_t> full_codes, full_scales;
    fill_full_head(vocab, code_rb, scale_rb, &full_codes, &full_scales);
    const std::vector<std::pair<uint32_t, uint32_t>> shards = {{0u, 43104u}, {43104u, 43104u}, {86208u, 43072u}};
    const auto code_planes = split_planes(full_codes, code_rb, shards);
    const auto scale_planes = split_planes(full_scales, scale_rb, shards);
    std::vector<std::vector<uint8_t>> compact_codes, compact_scales;
    build_compact_base(base, code_planes, scale_planes, code_rb, scale_rb, &compact_codes, &compact_scales);
    const uint64_t compact_bytes_before = [&] {
        uint64_t b = 0;
        for (const auto& v : compact_codes) b += v.size();
        for (const auto& v : compact_scales) b += v.size();
        return b;
    }();

    std::vector<uint32_t> current_ids = base.ids;
    for (const Case& c : cases) {
        const auto& prompt = *c.prompt;
        dspark::DynPlan plan;
        const auto t_plan0 = std::chrono::steady_clock::now();
        CHECK(dspark::build_plan(base, prompt, on_cfg, &plan, &why));
        const auto t_plan1 = std::chrono::steady_clock::now();
        CHECK(plan.prompt_missing == c.expect_missing);
        // (a) every prompt token id is in the shortlist after injection.
        CHECK(prompt_covered(plan, prompt));
        CHECK(plan.prompt_newly_covered == unique_count(prompt));
        // (b) ids/inverse round-trip and 3-rank stripe balance remain exact.
        CHECK(dspark::validate_plan(base, plan, &why));
        CHECK(plan.n == base.n && plan.vocab == base.vocab && plan.n_ranks == base.n_ranks);
        CHECK(plan.rank_count == base.rank_count && plan.rank_offset == base.rank_offset);
        CHECK(plan.rank_count[0] == 10944u && plan.rank_count[1] == 10944u && plan.rank_count[2] == 10880u);
        CHECK(dspark::balanced(base));
        {
            std::vector<uint8_t> seen(plan.vocab, 0u);
            uint64_t present = 0;
            for (uint32_t row = 0; row < plan.n; ++row) {
                const uint32_t id = plan.ids[row];
                CHECK(id < plan.vocab && !seen[id]);
                seen[id] = 1;
                CHECK(plan.inverse[id] == row);
                ++present;
            }
            CHECK(present == plan.n);
            for (uint32_t t = 0; t < plan.vocab; ++t)
                if (plan.inverse[t] != 0xFFFFFFFFu)
                    CHECK(plan.inverse[t] < plan.n && plan.ids[plan.inverse[t]] == t);
        }
        // Protected ranges survive: every base id in 0..258 and 128000..129279 still present.
        for (uint32_t id = 0; id <= 258u; ++id)
            if (base.inverse[id] != 0xFFFFFFFFu) CHECK(plan.inverse[id] != 0xFFFFFFFFu);
        for (uint32_t id = 128000u; id <= 129279u; ++id)
            if (base.inverse[id] != 0xFFFFFFFFu) CHECK(plan.inverse[id] != 0xFFFFFFFFu);
        // Eviction tail order: no protected row ever in swaps.
        for (const auto& sw : plan.swaps) {
            CHECK(!dspark::protected_id(sw.old_id));
            CHECK(sw.new_id == plan.ids[sw.row] && sw.old_id == base.ids[sw.row]);
            CHECK(sw.rank < 3u && sw.row == base.rank_offset[sw.rank] + sw.local_row);
        }
        if (c.expect_missing) {
            CHECK(plan.injected.size() == c.expect_missing);
            CHECK(plan.swaps.size() == c.expect_missing);
            CHECK(plan.dropped.empty());
        } else {
            CHECK(plan.injected.empty() && plan.swaps.empty() && plan.dropped.empty());
        }

        // Runtime update path: diff against the current row layout, gather only swapped rows.
        size_t expect_changes = 0;
        for (uint32_t row = 0; row < base.n; ++row) expect_changes += (current_ids[row] != plan.ids[row]);
        std::vector<dspark::RowSwap> diff;
        CHECK(dspark::diff_swaps(base, plan.ids, current_ids, &diff, &why));
        CHECK(diff.size() == expect_changes);
        std::vector<dspark::RowUpdate> ups;
        const auto t_g0 = std::chrono::steady_clock::now();
        CHECK(dspark::gather_swapped_rows(code_planes, scale_planes, code_rb, scale_rb, diff, &ups, &why));
        const auto t_g1 = std::chrono::steady_clock::now();
        CHECK(ups.size() == diff.size());
        apply_updates(&compact_codes, &compact_scales, code_rb, scale_rb, ups);
        current_ids = plan.ids;
        // (c) every replaced compact row matches the full-vocabulary lm_head row bit-for-bit.
        for (const auto& sw : diff) {
            const uint32_t rows = base.rank_count[sw.rank];
            CHECK(sw.local_row < rows);
            const uint8_t* cc = compact_codes[sw.rank].data() + static_cast<size_t>(sw.local_row) * code_rb;
            const uint8_t* cs = compact_scales[sw.rank].data() + static_cast<size_t>(sw.local_row) * scale_rb;
            const uint8_t* fc = full_codes.data() + static_cast<size_t>(sw.new_id) * code_rb;
            const uint8_t* fs = full_scales.data() + static_cast<size_t>(sw.new_id) * scale_rb;
            CHECK(std::memcmp(cc, fc, code_rb) == 0);
            CHECK(std::memcmp(cs, fs, scale_rb) == 0);
        }
        // And every untouched row still matches its (new or base) id in the full head.
        for (uint32_t r = 0; r < base.n_ranks; ++r) {
            for (uint32_t lr = 0; lr < base.rank_count[r]; ++lr) {
                const uint32_t row = base.rank_offset[r] + lr;
                const uint32_t id = plan.ids[row];
                const uint8_t* cc = compact_codes[r].data() + static_cast<size_t>(lr) * code_rb;
                const uint8_t* cs = compact_scales[r].data() + static_cast<size_t>(lr) * scale_rb;
                CHECK(std::memcmp(cc, full_codes.data() + static_cast<size_t>(id) * code_rb, code_rb) == 0);
                CHECK(std::memcmp(cs, full_scales.data() + static_cast<size_t>(id) * scale_rb, scale_rb) == 0);
            }
        }
        const double plan_us = std::chrono::duration<double, std::micro>(t_plan1 - t_plan0).count();
        const double gather_us = std::chrono::duration<double, std::micro>(t_g1 - t_g0).count();
        const uint64_t upload_bytes =
            static_cast<uint64_t>(diff.size()) * (code_rb + scale_rb + sizeof(uint32_t));
        std::printf("  %-8s tokens=%zu unique=%u missing=%u injected=%zu dropped=%zu swaps=%zu "
                    "prompt_cov=%u/%u plan=%.1fus gather=%.1fus payload=%llu B\n",
                    c.name, prompt.size(), plan.prompt_unique, plan.prompt_missing, plan.injected.size(),
                    plan.dropped.size(), diff.size(), plan.prompt_newly_covered, plan.prompt_unique, plan_us,
                    gather_us, static_cast<unsigned long long>(upload_bytes));
        CHECK(plan.dropped.empty());
    }
    // Zero extra VRAM: compact head byte footprint unchanged.
    uint64_t compact_bytes_after = 0;
    for (const auto& v : compact_codes) compact_bytes_after += v.size();
    for (const auto& v : compact_scales) compact_bytes_after += v.size();
    CHECK(compact_bytes_after == compact_bytes_before);

    // Rebuild a previous prompt (P_RAW) after P_REPEAT restored all base rows: swaps are applied cleanly.
    {
        dspark::DynPlan plan;
        CHECK(dspark::build_plan(base, kPRaw, on_cfg, &plan, &why));
        std::vector<dspark::RowSwap> diff;
        CHECK(dspark::diff_swaps(base, plan.ids, current_ids, &diff, &why));
        CHECK(diff.size() == 6u);
    }

    // Text-table eviction order test: force a known least-frequent tail slot and verify it is evicted first.
    {
        dspark::Shortlist b2 = base;
        b2.freq_order.clear();
        b2.freq_order.reserve(b2.n);
        uint32_t victim_id = b2.ids[b2.n / 2u];  // non-protected static-present id at a middle row
        if (dspark::protected_id(victim_id)) victim_id = b2.ids[b2.n / 2u - 1u];
        CHECK(!dspark::protected_id(victim_id));
        const uint32_t victim_row = b2.inverse[victim_id];
        CHECK(victim_row != 0xFFFFFFFFu);
        for (uint32_t id : b2.ids)
            if (id != victim_id) b2.freq_order.push_back(id);
        b2.freq_order.push_back(victim_id);  // lowest frequency: last in freq_order
        const auto slots = dspark::eviction_slots(b2);
        CHECK(!slots.empty() && slots[0] == victim_row);
        dspark::DynPlan p;
        CHECK(dspark::build_plan(b2, kPCode, on_cfg, &p, &why));
        CHECK(p.injected.size() == 2u);
        CHECK(p.inverse[victim_id] == 0xFFFFFFFFu);  // tail slot evicted
        CHECK(!p.injected.empty() && p.ids[victim_row] == p.injected[0]);
    }

    // Text FR-Spec table loader retains the ranked frequency order (most frequent first) so the dynamic
    // shortlist evicts the real lowest-frequency tail rather than a token-id heuristic.
    {
        const uint32_t small_n = 384u;  // 3 balanced stripes of 128 (64-row granules)
        std::vector<uint32_t> ranked;
        ranked.reserve(small_n);
        for (uint32_t id = 0; id < small_n; ++id)
            if (id != 300u) ranked.push_back(id);
        ranked.push_back(300u);  // least frequent non-protected id at the very end
        std::string text = "# vegajet fr-spec frequency table v1\n# vocab 129280\n";
        for (size_t i = 0; i < ranked.size(); ++i) {
            text += std::to_string(ranked[i]);
            text += " ";
            text += std::to_string(ranked.size() - i);
            text += "\n";
        }
        char tmpl[] = "dspark-dyn-text-XXXXXX";
        const int fd = mkstemp(tmpl);
        CHECK(fd >= 0);
        if (fd >= 0) {
            CHECK(::write(fd, text.data(), text.size()) == static_cast<ssize_t>(text.size()));
            ::close(fd);
            dspark::Shortlist tb;
            CHECK(dspark::load(tmpl, &tb, &why));
            CHECK(tb.n == small_n && tb.n_ranks == 3u);
            CHECK(tb.freq_order.size() == small_n && tb.freq_order.back() == 300u);
            CHECK(tb.rank_count[0] == 128u && tb.rank_count[1] == 128u && tb.rank_count[2] == 128u);
            const auto slots = dspark::eviction_slots(tb);
            CHECK(!slots.empty() && tb.ids[slots[0]] == 300u);
            // Protected ids are never selected even when they sit at the tail of the frequency list.
            for (uint32_t row : slots) CHECK(!dspark::protected_id(tb.ids[row]));
            dspark::DynPlan tp_plan;
            CHECK(dspark::build_plan(tb, {300, 1, 7000}, on_cfg, &tp_plan, &why));
            CHECK(tp_plan.inverse[300] == tb.inverse[300]);  // prompt hit, even at the eviction tail
            CHECK(tp_plan.inverse[383] == 0xFFFFFFFFu);       // next eligible slot instead
            CHECK(tp_plan.prompt_newly_covered == 3u);
            std::vector<int32_t> saturated(ranked.begin(), ranked.end());
            saturated.push_back(7000);
            CHECK(dspark::build_plan(tb, saturated, on_cfg, &tp_plan, &why));
            CHECK(tp_plan.swaps.empty() && tp_plan.dropped == std::vector<uint32_t>{7000});
            CHECK(tp_plan.ids == tb.ids);
            CHECK(tp_plan.inverse[7000] == 0xFFFFFFFFu);  // no safe slot left
            CHECK(tp_plan.inverse[1] != 0xFFFFFFFFu);     // protected id preserved
            std::remove(tmpl);
        }
    }

    // Markov-bias row update encodings (Wave64 raw F32, BF16, Q8Exact) match their source rows.
    {
        const uint32_t cols = 64u, rank_rows = 4u, lr = 2u;
        std::vector<float> f(cols);
        for (uint32_t j = 0; j < cols; ++j) f[j] = static_cast<float>(static_cast<int>(j % 7u) - 3);
        std::vector<uint8_t> src(cols * 4u);
        std::memcpy(src.data(), f.data(), src.size());
        dspark::BiasRowUpdate u;
        CHECK(dspark::pack_bias_row(src.data(), cols, lr, rank_rows, vjdsparkstraight::Wave64, &u, &why));
        CHECK(u.code_off == static_cast<uint64_t>(lr) * cols * 4u && u.code.size() == cols * 4u);
        CHECK(std::memcmp(u.code.data(), src.data(), src.size()) == 0);
        CHECK(dspark::pack_bias_row(src.data(), cols, lr, rank_rows, vjdsparkv2::kQ8Exact, &u, &why));
        CHECK(u.code_off == static_cast<uint64_t>(lr) * cols && u.code.size() == cols);
        CHECK(u.scale_off == static_cast<uint64_t>(rank_rows) * cols + static_cast<uint64_t>(lr) * (cols / 32u) * 4u);
        CHECK(u.scale.size() == (cols / 32u) * 4u);
        // BF16-representable values pack and unpack exactly (high 16 bits preserved, low 16 zero).
        std::vector<uint8_t> bf = src;
        for (uint32_t j = 0; j < cols; ++j) bf[j * 4u] = 0u, bf[j * 4u + 1u] = 0u;
        CHECK(dspark::pack_bias_row(bf.data(), cols, lr, rank_rows, vjdsparkstraight::BF16, &u, &why));
        CHECK(u.code_off == static_cast<uint64_t>(lr) * cols * 2u && u.code.size() == cols * 2u);
        for (uint32_t j = 0; j < cols; ++j)
            CHECK(u.code[j * 2u] == bf[j * 4u + 2u] && u.code[j * 2u + 1u] == bf[j * 4u + 3u]);
    }

    // Full-vocabulary path: VEGAJET_DSPARK_SHORTLIST=0 explicitly disables the 32K shortlist (draft head = full vocab).
    {
        ::setenv(dspark::kEnvVar, "0", 1);
        const auto sp = dspark::resolve_path({}, false);
        CHECK(sp.path.empty() && !sp.explicit_env);
        CHECK(dspark::object_if_armed() == nullptr);
        ::unsetenv(dspark::kEnvVar);
    }

    ::unsetenv(dspark::kDynEnvVar);
    if (fails) std::printf("test_dspark_dyn_shortlist: FAILED %d / %d checks\n", fails, checks);
    else std::printf("test_dspark_dyn_shortlist: PASS (%d checks)\n", checks);
    return fails ? 1 : 0;
}
