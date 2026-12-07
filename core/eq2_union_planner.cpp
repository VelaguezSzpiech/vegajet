// SPDX-License-Identifier: AGPL-3.0-only
// Equation 2 EVICT expert-union deduplication + cache-hint planner. See core/eq2_union_planner.hpp.
#include "core/eq2_union_planner.hpp"

#include <cstring>

namespace vegajet::eq2 {
namespace {

// Probe table for the dedup pass: 2 * kMaxSlots buckets for at most kMaxSlots distinct experts, so linear
// probing always finds a free bucket (load factor <= 0.5). Buckets hold (expert_id + 1, 0 = empty) and the
// probe compares the full id, so a probe-index collision can never merge two experts or double-count one.
inline constexpr uint32_t kProbeCap = 2u * kMaxSlots;
static_assert((kProbeCap & (kProbeCap - 1u)) == 0u, "probe table size must be a power of two");

// Reasons are static strings: the caller never has to free or copy them.
constexpr const char* kWhyOk = nullptr;
constexpr const char* kWhyMZero = "M == 0: a union batch needs at least one token";
constexpr const char* kWhyMTooLarge = "M > kMaxM: token block exceeds the union batch";
constexpr const char* kWhyTopKZero = "top_k == 0: a token must route to at least one expert";
constexpr const char* kWhyTopKTooLarge = "top_k > kMaxTopK: too many experts per token";
constexpr const char* kWhyIdsNull = "top_ids == nullptr: routing ids are required";
constexpr const char* kWhyMaskNull = "shared_expert_mask == nullptr: strict build requires a mask";
constexpr const char* kWhyEZero = "n_experts_local == 0: no expert domain";
constexpr const char* kWhyETooLarge = "n_experts_local > kMaxExpertId: expert domain exceeds the planner";
constexpr const char* kWhyTpWorld = "tp_world must be 1 or 3";
constexpr const char* kWhyTpRank = "tp_rank >= tp_world";
constexpr const char* kWhyNegId = "top_ids contains a negative expert id";
constexpr const char* kWhyIdGeLocal = "top_ids expert id >= n_experts_local";
constexpr const char* kWhyIdGeMax = "top_ids expert id >= kMaxExpertId";
constexpr const char* kWhyMaskFlag = "shared_expert_mask entry is not 0 or 1";
constexpr const char* kWhyInternal = "internal: produced plan violates the frozen ABI invariants";

// Zeroes the plan and sets the reason, so a refused build can never hand back a partial plan.
Eq2UnionBuildResult refuse(Eq2UnionBuildResult& r, const char* why) noexcept {
    std::memset(static_cast<void*>(&r.plan), 0, sizeof(r.plan));
    r.ok = false;
    r.why = why;
    return r;
}

Eq2PackResult refuse_pack(Eq2PackResult& r, const char* why) noexcept {
    std::memset(static_cast<void*>(&r.plan), 0, sizeof(r.plan));
    r.ok = false;
    r.why = why;
    return r;
}

Eq2UnionBuildResult build_impl(const Eq2RoutingInput& in, bool require_mask) noexcept {
    Eq2UnionBuildResult r{};
    std::memset(static_cast<void*>(&r.plan), 0, sizeof(r.plan));

    // ---- shape validation (fail closed, static reason, plan already zeroed) ----
    if (in.M == 0u) return refuse(r, kWhyMZero);
    if (in.M > kMaxM) return refuse(r, kWhyMTooLarge);
    if (in.top_k == 0u) return refuse(r, kWhyTopKZero);
    if (in.top_k > kMaxTopK) return refuse(r, kWhyTopKTooLarge);
    if (in.top_ids == nullptr) return refuse(r, kWhyIdsNull);
    if (in.n_experts_local == 0u) return refuse(r, kWhyEZero);
    if (in.n_experts_local > kMaxExpertId) return refuse(r, kWhyETooLarge);
    if (in.shared_expert_mask == nullptr && require_mask) return refuse(r, kWhyMaskNull);
    if (in.tp_world != 1u && in.tp_world != 3u) return refuse(r, kWhyTpWorld);
    if (in.tp_rank >= in.tp_world) return refuse(r, kWhyTpRank);

    const uint32_t n_slots = in.M * in.top_k; // <= kMaxSlots by the checks above

    // ---- counting pass: one token-major sweep over the M * top_k ids ----
    uint32_t probe_key[kProbeCap];    // expert_id + 1, 0 == empty bucket
    uint32_t probe_entry[kProbeCap];  // discovered-expert index of that bucket
    uint32_t disc_id[kMaxUnion];      // unique expert ids, in first-occurrence order
    uint32_t disc_hits[kMaxUnion];    // their hit counts
    uint32_t entry_of_slot[kMaxSlots];// slot -> discovered-expert index
    std::memset(probe_key, 0, sizeof(probe_key));
    uint32_t n_disc = 0;

    for (uint32_t s = 0; s < n_slots; ++s) {
        const int32_t raw = in.top_ids[s];
        if (raw < 0) return refuse(r, kWhyNegId);
        const uint32_t id = static_cast<uint32_t>(raw);
        if (id >= in.n_experts_local) return refuse(r, kWhyIdGeLocal);
        if (id >= kMaxExpertId) return refuse(r, kWhyIdGeMax);

        const uint32_t key = id + 1u; // id + 1 >= 1, so it never collides with the empty marker
        uint32_t h = key & (kProbeCap - 1u);
        for (;;) {
            if (probe_key[h] == 0u) {
                probe_key[h] = key;
                probe_entry[h] = n_disc;
                disc_id[n_disc] = id;
                disc_hits[n_disc] = 1u;
                entry_of_slot[s] = n_disc;
                ++n_disc;
                break;
            }
            if (probe_key[h] == key) { // exact id match: the only way a count can grow
                ++disc_hits[probe_entry[h]];
                entry_of_slot[s] = probe_entry[h];
                break;
            }
            h = (h + 1u) & (kProbeCap - 1u);
        }
    }

    // ---- ordering: hit_count descending, then expert id ascending inside a hit tier ----
    // Counting sort over the hit counts (1 .. n_slots, O(n_disc + n_slots)) into descending tier order, then an
    // insertion sort by id inside each tier. Both are bounded by kMaxSlots; no scan over the expert domain.
    uint32_t order[kMaxUnion];
    {
        uint32_t tier_off[kMaxSlots + 2u];
        std::memset(tier_off, 0, sizeof(tier_off));
        for (uint32_t i = 0; i < n_disc; ++i) ++tier_off[disc_hits[i]];
        uint32_t above = 0;
        for (uint32_t hc = n_slots; hc >= 1u; --hc) {
            const uint32_t n_at = tier_off[hc];
            tier_off[hc] = above;
            above += n_at;
        }
        for (uint32_t i = 0; i < n_disc; ++i) order[tier_off[disc_hits[i]]++] = i; // stable in discovery order
    }
    {
        uint32_t a = 0;
        while (a < n_disc) {
            uint32_t b = a + 1u;
            while (b < n_disc && disc_hits[order[b]] == disc_hits[order[a]]) ++b;
            for (uint32_t x = a + 1u; x < b; ++x) {
                const uint32_t v = order[x];
                uint32_t y = x;
                while (y > a && disc_id[order[y - 1u]] > disc_id[v]) {
                    order[y] = order[y - 1u];
                    --y;
                }
                order[y] = v;
            }
            a = b;
        }
    }

    // ---- fill the expert entries ----
    Eq2ExpertUnionPlan& p = r.plan;
    p.M = in.M;
    p.top_k = in.top_k;
    p.n_experts_local = in.n_experts_local;
    p.tp_rank = in.tp_rank;
    p.tp_world = in.tp_world;
    p.n_slots = n_slots;
    p.n_union = n_disc;

    uint32_t final_of_disc[kMaxUnion];
    uint32_t cursor[kMaxUnion];
    uint32_t begin = 0;
    uint32_t streamed = 0;
    for (uint32_t pos = 0; pos < n_disc; ++pos) {
        const uint32_t d = order[pos];
        const uint32_t id = disc_id[d];
        const uint32_t shared = in.shared_expert_mask ? static_cast<uint32_t>(in.shared_expert_mask[id]) : 0u;
        if (shared > 1u) return refuse(r, kWhyMaskFlag);

        ExpertEntry& e = p.experts[pos];
        e.expert_id = id;
        e.hit_count = disc_hits[d];
        e.slot_begin = begin;
        e.slot_count = disc_hits[d];
        e.is_shared = shared;
        e.use_l2_cache = use_l2_cache_for(disc_hits[d], shared);
        e.shard = expert_shard(id, in.tp_world);
        e.reserved0 = 0u;
        if (e.use_l2_cache == 0u) ++streamed;
        begin += e.slot_count;

        final_of_disc[d] = pos;
        cursor[pos] = e.slot_begin;
    }
    p.n_streamed = streamed;

    // ---- scatter pass: second token-major sweep, so every expert's slots land in (token, slot) order ----
    for (uint32_t t = 0; t < in.M; ++t) {
        for (uint32_t k = 0; k < in.top_k; ++k) {
            const uint32_t pos = final_of_disc[entry_of_slot[t * in.top_k + k]];
            SlotRef& ref = p.slots[cursor[pos]++];
            ref.token_idx = t;
            ref.slot_idx = k;
        }
    }

    // Never hand back a plan the frozen contract would reject.
    if (plan_violation(p) != nullptr) return refuse(r, kWhyInternal);

    r.ok = true;
    r.why = kWhyOk;
    return r;
}

} // namespace

Eq2UnionBuildResult build_union_plan(const Eq2RoutingInput& in) noexcept { return build_impl(in, false); }

Eq2UnionBuildResult build_union_plan_strict(const Eq2RoutingInput& in) noexcept { return build_impl(in, true); }

const char* packed_plan_violation(const Eq2ExpertUnionPlan& p) noexcept {
    if (p.M == 0u || p.M > kMaxM) return "packed: M out of range";
    if (p.top_k == 0u || p.top_k > kMaxTopK) return "packed: top_k out of range";
    if (p.n_experts_local == 0u || p.n_experts_local > kMaxExpertId) return "packed: n_experts_local out of range";
    if (p.tp_world != 1u && p.tp_world != 3u) return "packed: tp_world must be 1 or 3";
    if (p.tp_rank >= p.tp_world) return "packed: tp_rank out of range";
    if (p.n_slots > p.M * p.top_k) return "packed: n_slots > M * top_k";
    if (p.n_union > p.n_slots) return "packed: n_union > n_slots";
    if (p.n_union == 0u) return p.n_slots == 0u ? nullptr : "packed: empty union still carries slots";

    uint32_t expect_begin = 0;
    uint32_t streamed = 0;
    for (uint32_t e = 0; e < p.n_union; ++e) {
        const ExpertEntry& x = p.experts[e];
        if (x.expert_id >= p.n_experts_local) return "packed: expert_id out of range";
        if (x.expert_id >= kMaxExpertId) return "packed: expert_id >= kMaxExpertId";
        if (x.hit_count == 0u) return "packed: hit_count == 0";
        if (x.slot_count != x.hit_count) return "packed: slot_count != hit_count";
        if (x.slot_begin != expect_begin) return "packed: expert slot ranges are not contiguous";
        if (x.is_shared > 1u) return "packed: is_shared is not a flag";
        if (x.use_l2_cache != use_l2_cache_for(x.hit_count, x.is_shared))
            return "packed: cache hint disagrees with hit_count";
        if (x.shard != expert_shard(x.expert_id, p.tp_world)) return "packed: shard disagrees with expert_id";
        if (x.reserved0 != 0u) return "packed: reserved0 is not zero";
        if (x.use_l2_cache == 0u) ++streamed;
        expect_begin += x.slot_count;
        if (e && p.experts[e - 1u].hit_count < x.hit_count) return "packed: experts are not sorted heaviest-first";
        if (e && p.experts[e - 1u].hit_count == x.hit_count && p.experts[e - 1u].expert_id > x.expert_id)
            return "packed: equal-hit experts are not in ascending id order";
        if (e && p.experts[e - 1u].expert_id == x.expert_id) return "packed: duplicate expert in union";
    }
    if (expect_begin != p.n_slots) return "packed: expert slot ranges do not cover every slot";
    if (streamed != p.n_streamed) return "packed: n_streamed disagrees with the cache hints";

    // Slot hygiene: in range, and never the same (token, slot) pair twice. A rank-local view keeps a subset of
    // the pairs, so full coverage is only demanded when the view claims the whole batch.
    for (uint32_t s = 0; s < p.n_slots; ++s) {
        if (p.slots[s].token_idx >= p.M) return "packed: slot token_idx out of range";
        if (p.slots[s].slot_idx >= p.top_k) return "packed: slot slot_idx out of range";
    }
    for (uint32_t s = 0; s < p.n_slots; ++s) {
        for (uint32_t q = s + 1u; q < p.n_slots; ++q) {
            if (p.slots[s].token_idx == p.slots[q].token_idx && p.slots[s].slot_idx == p.slots[q].slot_idx)
                return "packed: a (token, slot) pair appears twice";
        }
    }
    if (p.n_slots == p.M * p.top_k) {
        for (uint32_t t = 0; t < p.M; ++t) {
            for (uint32_t k = 0; k < p.top_k; ++k) {
                uint32_t n = 0;
                for (uint32_t s = 0; s < p.n_slots; ++s) {
                    if (p.slots[s].token_idx == t && p.slots[s].slot_idx == k) ++n;
                }
                if (n != 1u) return "packed: a (token, slot) pair is missing or duplicated";
            }
        }
    }
    return nullptr;
}

Eq2PackResult pack_plan_for_rank(const Eq2ExpertUnionPlan& full, uint32_t rank) noexcept {
    Eq2PackResult r{};
    std::memset(static_cast<void*>(&r.plan), 0, sizeof(r.plan));

    const char* bad = packed_plan_violation(full);
    if (bad != nullptr) return refuse_pack(r, bad);
    if (rank >= full.tp_world) return refuse_pack(r, kWhyTpRank);

    if (full.tp_world == 1u) { // replicated expert table: the rank-local view is the plan itself
        std::memcpy(static_cast<void*>(&r.plan), &full, sizeof(full));
        r.ok = true;
        r.why = kWhyOk;
        return r;
    }

    Eq2ExpertUnionPlan& p = r.plan;
    p.M = full.M;
    p.top_k = full.top_k;
    p.n_experts_local = full.n_experts_local;
    p.tp_rank = rank;
    p.tp_world = full.tp_world;

    uint32_t n_slots = 0;
    uint32_t streamed = 0;
    for (uint32_t e = 0; e < full.n_union; ++e) {
        const ExpertEntry& src = full.experts[e];
        if (src.shard != rank) continue; // owned by another rank: this rank never reads that expert
        ExpertEntry& dst = p.experts[p.n_union];
        dst = src;
        dst.slot_begin = n_slots;
        for (uint32_t i = 0; i < src.slot_count; ++i) {
            p.slots[n_slots + i] = full.slots[src.slot_begin + i]; // order inside the expert is preserved
        }
        n_slots += src.slot_count;
        if (dst.use_l2_cache == 0u) ++streamed;
        ++p.n_union;
    }
    p.n_slots = n_slots;
    p.n_streamed = streamed;

    const char* self = packed_plan_violation(p);
    if (self != nullptr) return refuse_pack(r, self);

    r.ok = true;
    r.why = kWhyOk;
    return r;
}

} // namespace vegajet::eq2
