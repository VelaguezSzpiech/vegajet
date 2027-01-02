// SPDX-License-Identifier: AGPL-3.0-only
// D03 / P07: width-specific launch replay and multi-slot draft launch replay.
//
// CPU host-side model of HY4.1 launch-list preparation. A fresh list is built
// from the shape and per-step state each time (current early list preparation).
// The candidate caches a shape/width/active-mask/rank-specific template plus a
// field patch table, applies only changed fields in place, and invalidates on
// pointer, slot generation, rank, shape, width or active-mask changes.
//
// This is a host CPU model; it does not claim GPU idle-gap or device speed.
#pragma once
#include "common.hpp"
#include "trial_config.hpp"
#include <bit>
#include <stdexcept>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace vegajet::hy41::trials {

enum class LaunchKind : uint16_t {
    QueryNorm = 0, QB, IndexStore, IndexScore, IndexPick, Attend, Slice, Beside, Window, Sparse, Out,
    FarPack, FarStore, FarScan, FarMerge, Site, HcSite, DraftEmbed, DraftNorm, DraftMM, DraftAttn, DraftHead,
    Count
};

struct KernelCall {
    uint32_t kernel_id = 0;
    uint16_t layer = 0;
    uint32_t groups = 0;
    uint32_t block = 0;
    uint32_t bytes = 0;
    std::array<uint32_t, 16> args{};
    bool operator==(const KernelCall& o) const = default;
};

struct PlanShape {
    uint32_t layers = kLayers;
    uint32_t rank = 0;
    uint32_t width = 1;         // native verifier width 1..4
    uint32_t active_mask = 0x1; // bit per slot
    uint32_t slots = 1;
    uint32_t per_layer_launches = 14;
    std::array<uint64_t, 8> addrs{}; // stable buffer/slot base addresses
};

struct PlanState {
    uint32_t pos = 0;
    uint32_t tag = 1;
    uint32_t site = 1;
    uint32_t epoch = 0;
    uint32_t sepoch = 0;
};

inline uint64_t hash_shape(const PlanShape& s) {
    uint64_t h = 1469598103934665603ull;
    const auto fold = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
    fold(s.layers); fold(s.rank); fold(s.width); fold(s.active_mask); fold(s.slots); fold(s.per_layer_launches);
    for (uint64_t a : s.addrs) fold(a);
    return h;
}

enum class PatchKind : uint8_t {
    None, Pos, ScanN, Slice, Beside, WinEpoch, SparseEpoch, SiteTag, HcExchange, FarStage, FarScan, FarMerge
};

inline PatchKind patch_kind(uint32_t kid) {
    switch (LaunchKind(kid)) {
        case LaunchKind::QueryNorm: case LaunchKind::IndexStore: case LaunchKind::Attend: return PatchKind::Pos;
        case LaunchKind::IndexScore: case LaunchKind::IndexPick: return PatchKind::ScanN;
        case LaunchKind::Slice: return PatchKind::Slice;
        case LaunchKind::Beside: return PatchKind::Beside;
        case LaunchKind::Window: return PatchKind::WinEpoch;
        case LaunchKind::Sparse: return PatchKind::SparseEpoch;
        case LaunchKind::Site: return PatchKind::SiteTag;
        case LaunchKind::HcSite: return PatchKind::HcExchange;
        case LaunchKind::FarPack: case LaunchKind::FarStore: return PatchKind::FarStage;
        case LaunchKind::FarScan: return PatchKind::FarScan;
        case LaunchKind::FarMerge: return PatchKind::FarMerge;
        default: return PatchKind::None;
    }
}

inline void fill_base_call(uint32_t layer, uint32_t idx, const PlanShape& sh, const PlanState& st, KernelCall& c) {
    static constexpr LaunchKind kinds[14] = {
        LaunchKind::QueryNorm, LaunchKind::QB, LaunchKind::IndexStore, LaunchKind::IndexScore,
        LaunchKind::IndexPick, LaunchKind::Attend, LaunchKind::Slice, LaunchKind::Beside,
        LaunchKind::Window, LaunchKind::Sparse, LaunchKind::Out, LaunchKind::FarPack, LaunchKind::Site, LaunchKind::HcSite};
    const LaunchKind kind = kinds[idx % 14u];
    c = KernelCall{};
    c.kernel_id = uint32_t(kind);
    c.layer = uint16_t(layer);
    c.block = 256;
    c.groups = 1;
    c.bytes = 64;
    const uint32_t which = 4; // keep addresses separate from patched fields
    c.args[8] = sh.rank; c.args[9] = sh.active_mask; c.args[10] = sh.width;
    const uint64_t base = sh.addrs[(layer + idx) % 8u];
    c.args[which] = uint32_t(base);
    c.args[(which + 1u) % 16u] = uint32_t(base >> 32);
    const auto next=sh.addrs[(layer + idx + 1u) % 8u];
    c.args[which+2] = uint32_t(next);
    c.args[which+3] = uint32_t(next>>32);
    const uint32_t pos = st.pos;
    switch (kind) {
        case LaunchKind::QueryNorm: case LaunchKind::IndexStore: case LaunchKind::Attend:
            c.args[0] = pos; c.groups = 40; break;
        case LaunchKind::QB:
            c.groups = 16; break;
        case LaunchKind::IndexScore: {
            const uint32_t n = pos / kPool;
            c.args[0] = n; c.args[1] = 0; c.groups = (n + 255u) / 256u; break;
        }
        case LaunchKind::IndexPick:
            c.args[0] = pos / kPool; c.args[1] = pos / kPool; c.groups = 1; break;
        case LaunchKind::Slice: {
            const uint32_t first = pos >= 1024u ? pos + 1u - 1024u : 0u;
            const uint32_t n = pos + 1u < 1024u ? pos + 1u : 1024u;
            const uint32_t tiles = (n + 63u) / 64u;
            c.args[0] = pos; c.args[1] = first; c.args[2] = n; c.args[3] = tiles;
            c.groups = 24u * tiles; break;
        }
        case LaunchKind::Beside:
            c.args[0] = 2048u - kPool + pos % kPool; c.groups = 48; break;
        case LaunchKind::Window:
            c.args[0] = pos; c.args[1] = st.epoch; c.groups = 64; break;
        case LaunchKind::Sparse:
            c.args[0] = pos; c.args[1] = st.sepoch; c.groups = 48; break;
        case LaunchKind::Out:
            c.groups = 120; break;
        case LaunchKind::FarPack:
            c.args[0] = pos; c.args[1] = sh.width; c.groups = 2; break;
        case LaunchKind::Site:
            c.args[0] = st.site; c.args[1] = st.tag; c.groups = 32; break;
        case LaunchKind::HcSite: {
            const uint64_t half = uint64_t(st.tag & 1u) * 64u * 16u * 16u;
            c.args[0] = st.tag; c.args[1] = uint32_t(half); c.args[2] = uint32_t(half >> 32); c.groups = 16; break;
        }
        default: break;
    }
}

// Fixed six far-stage calls appended to every modeled plan (wide context steady state).
inline uint32_t far_extra_count() { return 6u; }
inline void fill_far_extra(uint32_t i, const PlanShape& sh, const PlanState& st, KernelCall& c) {
    c = KernelCall{};
    c.layer = uint16_t(42u + (i % 4u));
    c.block = 256; c.bytes = 64;
    const uint64_t base = sh.addrs[(i * 3u + 1u) % 8u];
    c.args[4] = uint32_t(base); c.args[5] = uint32_t(base >> 32);
    switch (i % 4u) {
        case 0:
            c.kernel_id = uint32_t(LaunchKind::FarPack);
            c.args[0] = st.pos; c.args[1] = sh.width; c.groups = 2; break;
        case 1:
            c.kernel_id = uint32_t(LaunchKind::FarStore);
            c.args[0] = st.pos; c.args[1] = sh.width; c.groups = 1; break;
        case 2:
            c.kernel_id = uint32_t(LaunchKind::FarScan);
            c.args[0] = st.pos; c.args[1] = st.tag; c.groups = 60; break;
        default:
            c.kernel_id = uint32_t(LaunchKind::FarMerge);
            c.args[0] = st.pos / 256u; c.args[1] = st.tag; c.groups = 1; break;
    }
}

struct BuiltPlan {
    std::vector<KernelCall> calls;
    uint64_t checksum = 0;
};

inline uint64_t hash_calls(const std::vector<KernelCall>& calls) {
    uint64_t h = 1469598103934665603ull;
    for (const KernelCall& c : calls) {
        h = fnv1a64(&c.kernel_id, sizeof c.kernel_id, h);
        h = fnv1a64(&c.layer, sizeof c.layer, h);
        h = fnv1a64(&c.groups, sizeof c.groups, h);
        h = fnv1a64(&c.block, sizeof c.block, h);
        h = fnv1a64(&c.bytes, sizeof c.bytes, h);
        h = fnv1a64(c.args.data(), sizeof(uint32_t) * c.args.size(), h);
    }
    return h;
}

inline uint32_t calls_per_layer(const PlanShape& sh) {
    const uint32_t n = sh.per_layer_launches;
    return n ? n : 12u;
}

inline void validate_plan(const PlanShape& s, const PlanState& st) {
    if (!s.layers || s.layers > kLayers || s.rank >= kCards || !s.width || s.width > 4 ||
        !s.slots || s.slots > 8 || !s.active_mask || (s.active_mask >> s.slots) ||
        !s.per_layer_launches || uint64_t(s.layers)*calls_per_layer(s)+far_extra_count() > UINT16_MAX ||
        st.pos > 1048576u - s.width) throw std::invalid_argument("invalid verify plan");
}

// Synthetic fresh control, not the native early-list builder.
inline void build_plan_fresh(const PlanShape& sh, const PlanState& st, BuiltPlan& out) {
    validate_plan(sh, st);
    const uint32_t total = sh.layers * calls_per_layer(sh) + far_extra_count();
    out.calls.clear();
    out.calls.reserve(total);
    for (uint32_t l = 0; l < sh.layers; ++l)
        for (uint32_t i = 0; i < calls_per_layer(sh); ++i) {
            KernelCall c; fill_base_call(l, i, sh, st, c);
            out.calls.push_back(c);
        }
    for (uint32_t i = 0; i < far_extra_count(); ++i) {
        KernelCall c; fill_far_extra(i, sh, st, c);
        out.calls.push_back(c);
    }
    out.checksum = hash_calls(out.calls);
}

enum class InvalidateReason : uint8_t {
    None, Pointer, Rank, SlotGeneration, Shape, Width, ActiveMask, CapacityEvict, StaleAddress, StaleGeneration
};

struct PatchEnt {
    uint16_t call_idx = 0;
    uint8_t kind = 0;
};

struct ReplayStats {
    uint64_t hits = 0, misses = 0, patches_applied = 0, builds = 0, copies = 0;
    uint64_t invalid_pointer = 0, invalid_rank = 0, invalid_slot_gen = 0, invalid_shape = 0, invalid_width = 0, invalid_mask = 0, evictions = 0;
};

class LaunchReplayCache {
public:
    explicit LaunchReplayCache(size_t capacity = 16) : cap_(capacity ? capacity : 1) {}

    // Replay into the cached template in place. On return *calls points at the
    // materialized cached list (valid until the next prepare call). No copy of
    // the full call list is made on a hit; only patch fields are written.
    const std::vector<KernelCall>* prepare_view(const PlanShape& sh, const PlanState& st,
                                                const std::vector<uint64_t>& slot_generations,
                                                uint64_t& checksum, InvalidateReason* reason = nullptr) {
        validate_plan(sh, st);
        if (slot_generations.size() != sh.slots) throw std::invalid_argument("missing generation");
        const uint64_t shash = hash_shape(sh);
        InvalidateReason why = InvalidateReason::None;
        int found = -1;
        for (size_t i = 0; i < entries_.size(); ++i) {
            Entry& e = entries_[i];
            if (e.rank != sh.rank) { why = InvalidateReason::Rank; continue; }
            if (e.width != sh.width) { why = InvalidateReason::Width; continue; }
            if (e.active_mask != sh.active_mask || e.slots != sh.slots) { why = InvalidateReason::ActiveMask; continue; }
            if (e.layers != sh.layers || e.per_layer != sh.per_layer_launches) { why = InvalidateReason::Shape; continue; }
            if (e.hash != shash) { why = InvalidateReason::Pointer; continue; }
            if (e.addrs != sh.addrs) { why = InvalidateReason::StaleAddress; continue; }
            if (e.slot_generations != slot_generations) { why = InvalidateReason::SlotGeneration; continue; }
            found = int(i);
            break;
        }
        if (found < 0) {
            switch (why) {
                case InvalidateReason::Rank: ++stats_.invalid_rank; break;
                case InvalidateReason::Pointer: case InvalidateReason::StaleAddress: ++stats_.invalid_pointer; break;
                case InvalidateReason::Width: ++stats_.invalid_width; break;
                case InvalidateReason::Shape: ++stats_.invalid_shape; break;
                case InvalidateReason::ActiveMask: ++stats_.invalid_mask; break;
                case InvalidateReason::SlotGeneration: ++stats_.invalid_slot_gen; break;
                default: break;
            }
            if (entries_.size() >= cap_) {
                entries_.erase(entries_.begin());
                ++stats_.evictions;
                why = InvalidateReason::CapacityEvict;
            }
            Entry e;
            e.hash = shash; e.rank = sh.rank; e.width = sh.width; e.active_mask = sh.active_mask; e.slots = sh.slots;
            e.layers = sh.layers; e.per_layer = sh.per_layer_launches; e.addrs = sh.addrs;
            e.slot_generations = slot_generations;
            PlanState zero{};
            const uint32_t total = sh.layers * calls_per_layer(sh) + far_extra_count();
            e.calls.reserve(total);
            e.patch.reserve(total);
            for (uint32_t l = 0; l < sh.layers; ++l)
                for (uint32_t i = 0; i < calls_per_layer(sh); ++i) {
                    KernelCall c; fill_base_call(l, i, sh, zero, c);
                    e.calls.push_back(c);
                    const PatchKind pk = patch_kind(c.kernel_id);
                    if (pk != PatchKind::None) {
                        const uint16_t ci = uint16_t(e.calls.size() - 1u);
                        if (ci < UINT16_MAX) e.patch.push_back({ci, uint8_t(pk)});
                    }
                }
            for (uint32_t i = 0; i < far_extra_count(); ++i) {
                KernelCall c; fill_far_extra(i, sh, zero, c);
                e.calls.push_back(c);
                const PatchKind pk = patch_kind(c.kernel_id);
                if (pk != PatchKind::None) e.patch.push_back({uint16_t(e.calls.size() - 1u), uint8_t(pk)});
            }
            entries_.push_back(std::move(e));
            found = int(entries_.size() - 1);
            ++stats_.misses; ++stats_.builds;
            if (reason) *reason = why;
        } else {
            ++stats_.hits;
            if (reason) *reason = InvalidateReason::None;
        }
        Entry& e = entries_[size_t(found)];
        apply_patch(e, sh, st);
        checksum = e.last_checksum;
        return &e.calls;
    }

    void prepare(const PlanShape& sh, const PlanState& st, const std::vector<uint64_t>& slot_generations,
                 BuiltPlan& out, InvalidateReason* reason = nullptr) {
        uint64_t sum = 0;
        const auto* calls = prepare_view(sh, st, slot_generations, sum, reason);
        out.calls = *calls;
        out.checksum = sum;
        ++stats_.copies;
    }

    const ReplayStats& stats() const { return stats_; }
    uint64_t cache_bytes() const {
        uint64_t b = 0;
        for (const Entry& e : entries_) {
            b += sizeof(Entry) + e.calls.capacity() * sizeof(KernelCall) + e.patch.capacity() * sizeof(PatchEnt);
            b += e.slot_generations.capacity() * sizeof(uint64_t);
        }
        return b;
    }
    size_t entries() const { return entries_.size(); }
    size_t capacity() const { return cap_; }

private:
    struct Entry {
        uint64_t hash = 0, last_checksum = 0;
        uint32_t rank = 0, width = 0, active_mask = 0, slots = 0, layers = 0, per_layer = 0;
        std::array<uint64_t, 8> addrs{};
        std::vector<uint64_t> slot_generations;
        std::vector<KernelCall> calls;
        std::vector<PatchEnt> patch;
    };
    size_t cap_;
    std::vector<Entry> entries_;
    ReplayStats stats_;

    void apply_patch(Entry& e, const PlanShape& sh, const PlanState& st) {
        for (const PatchEnt& p : e.patch) {
            KernelCall& c = e.calls[p.call_idx];
            switch (PatchKind(p.kind)) {
                case PatchKind::Pos:
                    c.args[0] = st.pos; break;
                case PatchKind::ScanN: {
                    const uint32_t n = st.pos / kPool;
                    if (LaunchKind(c.kernel_id) == LaunchKind::IndexScore) { c.args[0] = n; c.args[1] = 0; c.groups = (n + 255u) / 256u; }
                    else { c.args[0] = n; c.args[1] = n; c.groups = 1; }
                    break;
                }
                case PatchKind::Slice: {
                    const uint32_t first = st.pos >= 1024u ? st.pos + 1u - 1024u : 0u;
                    const uint32_t n = st.pos + 1u < 1024u ? st.pos + 1u : 1024u;
                    c.args[0] = st.pos; c.args[1] = first; c.args[2] = n; c.args[3] = (n + 63u) / 64u;
                    c.groups = 24u * ((n + 63u) / 64u); break;
                }
                case PatchKind::Beside:
                    c.args[0] = 2048u - kPool + st.pos % kPool; break;
                case PatchKind::WinEpoch:
                    c.args[0] = st.pos; c.args[1] = st.epoch; break;
                case PatchKind::SparseEpoch:
                    c.args[0] = st.pos; c.args[1] = st.sepoch; break;
                case PatchKind::SiteTag:
                    c.args[0] = st.site; c.args[1] = st.tag; break;
                case PatchKind::HcExchange: {
                    c.args[0] = st.tag;
                    const uint64_t half = uint64_t(st.tag & 1u) * 64u * 16u * 16u;
                    c.args[1] = uint32_t(half); c.args[2] = uint32_t(half >> 32); break;
                }
                case PatchKind::FarStage:
                    c.args[0] = st.pos; c.args[1] = sh.width; break;
                case PatchKind::FarScan:
                    c.args[0] = st.pos; c.args[1] = st.tag; break;
                case PatchKind::FarMerge:
                    c.args[0] = st.pos / 256u; c.args[1] = st.tag; break;
                case PatchKind::None: break;
            }
            ++stats_.patches_applied;
        }
        e.last_checksum = hash_calls(e.calls);
    }
};

// --- P07: multi-slot draft launch replay -------------------------------------

struct SlotState {
    bool active = false;
    uint32_t slot = 0;
    uint32_t generation = 1;
    uint32_t width = 1;
    uint64_t base_addr = 0;
};

struct DraftBatchShape {
    uint32_t rank = 0;
    uint32_t active_mask = 0;
    std::array<SlotState, 8> slots{};
};

struct DraftBatchState {
    uint32_t pos = 0;
    uint32_t tag = 1;
    std::array<uint32_t, 8> bonus{};
};

inline uint32_t draft_calls_per_slot() { return kDraftLayers * 10u; } // 50 launches

inline void fill_draft_call(uint32_t layer, uint32_t idx, const SlotState& slot, const DraftBatchShape& bs,
                            const DraftBatchState& st, KernelCall& c) {
    c = KernelCall{};
    c.layer = uint16_t(layer);
    c.block = 256; c.bytes = 64;
    c.groups = 4 + (idx % 8u);
    c.kernel_id = uint32_t(LaunchKind::DraftEmbed) + (idx % 5u);
    c.args[0] = uint32_t(slot.base_addr);
    c.args[1] = uint32_t(slot.base_addr >> 32);
    c.args[2] = slot.slot;
    c.args[3] = bs.rank;
    c.args[4] = slot.width;
    c.args[5] = st.pos + layer;
    c.args[6] = st.bonus[slot.slot % 8u];
    c.args[7] = st.tag + layer + idx;
    c.args[8] = slot.generation;
    c.args[9] = idx == 0 ? 1u : 0u;
}

inline void validate_batch(const DraftBatchShape& bs) {
    if (bs.rank >= kCards || bs.active_mask > 255) throw std::invalid_argument("invalid draft batch");
    for (unsigned i=0; i<8; ++i) {
        const auto& x = bs.slots[i];
        if (x.active != bool(bs.active_mask & (1u<<i)) || (x.active && (x.slot != i || !x.width || x.width > 4)))
            throw std::invalid_argument("invalid draft slot");
    }
}

inline void build_draft_fresh(const DraftBatchShape& bs, const DraftBatchState& st, BuiltPlan& out) {
    validate_batch(bs);
    out.calls.clear();
    const uint32_t mask = bs.active_mask & 0xFFu;
    out.calls.reserve(uint32_t(std::popcount(mask)) * draft_calls_per_slot());
    for (uint32_t l = 0; l < kDraftLayers; ++l)
        for (uint32_t s = 0; s < 8u; ++s) {
            if (!(mask & (1u << s))) continue;
            for (uint32_t i = 0; i < 10u; ++i) {
                KernelCall c; fill_draft_call(l, i, bs.slots[s], bs, st, c);
                out.calls.push_back(c);
            }
    }
    out.checksum = hash_calls(out.calls);
}

struct MultiReplayStats {
    uint64_t hits = 0, misses = 0, rejected_stale = 0, rejected_generation = 0, rejected_mask = 0;
    uint64_t rejected_rank = 0, rejected_width = 0, patches = 0, evictions = 0;
};

class MultiSlotDraftReplay {
public:
    explicit MultiSlotDraftReplay(size_t capacity = 16) : cap_(capacity ? capacity : 1) {}

    const std::vector<KernelCall>* dispatch_view(const DraftBatchShape& bs, const DraftBatchState& st,
                                                 uint64_t& checksum, InvalidateReason* reason = nullptr) {
        const uint32_t mask = bs.active_mask & 0xFFu;
        validate_batch(bs);
        const uint64_t gens = gen_fingerprint(bs, mask);
        const uint64_t addrs = addr_fingerprint(bs, mask);
        const uint64_t widths = width_fingerprint(bs, mask);
        int found = -1;
        InvalidateReason why = InvalidateReason::None;
        for (size_t i = 0; i < entries_.size(); ++i) {
            Entry& e = entries_[i];
            if (e.rank != bs.rank) { why = InvalidateReason::Rank; ++stats_.rejected_rank; continue; }
            if (e.active_mask != mask) { why = InvalidateReason::ActiveMask; ++stats_.rejected_mask; continue; }
            if (e.gen_hash != gens) { why = InvalidateReason::SlotGeneration; ++stats_.rejected_generation; continue; }
            if (e.addr_hash != addrs || !addresses_match(e, bs, mask)) { why = InvalidateReason::StaleAddress; ++stats_.rejected_stale; continue; }
            if (e.width_hash != widths) { why = InvalidateReason::Width; ++stats_.rejected_width; continue; }
            found = int(i);
            break;
        }
        if (found < 0) {
            if (entries_.size() >= cap_) { entries_.erase(entries_.begin()); ++stats_.evictions; }
            Entry e; e.rank = bs.rank; e.active_mask = mask; e.gen_hash = gens; e.addr_hash = addrs;
            e.width_hash = widths; e.slots = bs.slots;
            DraftBatchState zero{}; zero.tag = 1;
            for (uint32_t l = 0; l < kDraftLayers; ++l)
                for (uint32_t s = 0; s < 8u; ++s) {
                    if (!(mask & (1u << s)) || !bs.slots[s].active) continue;
                    for (uint32_t i = 0; i < 10u; ++i) {
                        KernelCall c; fill_draft_call(l, i, bs.slots[s], bs, zero, c);
                        e.calls.push_back(c);
                        e.patch.push_back(uint16_t(e.calls.size() - 1u));
                    }
                }
            entries_.push_back(std::move(e));
            found = int(entries_.size() - 1);
            ++stats_.misses;
            if (reason) *reason = why;
        } else {
            ++stats_.hits;
            if (reason) *reason = InvalidateReason::None;
        }
        Entry& e = entries_[size_t(found)];
        apply(e, bs, st);
        checksum = e.last_checksum;
        return &e.calls;
    }

    void dispatch(const DraftBatchShape& bs, const DraftBatchState& st, BuiltPlan& out, InvalidateReason* reason = nullptr) {
        uint64_t sum = 0;
        const auto* calls = dispatch_view(bs, st, sum, reason);
        out.calls = *calls;
        out.checksum = sum;
    }

    const MultiReplayStats& stats() const { return stats_; }
    uint64_t cache_bytes() const {
        uint64_t b = 0;
        for (const Entry& e : entries_)
            b += sizeof(Entry) + e.calls.capacity() * sizeof(KernelCall) + e.patch.capacity() * sizeof(uint16_t);
        return b;
    }
    size_t entries() const { return entries_.size(); }
    size_t capacity() const { return cap_; }

private:
    struct Entry {
        uint32_t rank = 0;
        uint64_t active_mask = 0, gen_hash = 0, addr_hash = 0, width_hash = 0, last_checksum = 0;
        std::array<SlotState, 8> slots{};
        std::vector<KernelCall> calls;
        std::vector<uint16_t> patch;
    };
    size_t cap_;
    std::vector<Entry> entries_;
    MultiReplayStats stats_;

    static uint64_t gen_fingerprint(const DraftBatchShape& bs, uint32_t mask) {
        uint64_t h = 1469598103934665603ull;
        for (uint32_t s = 0; s < 8u; ++s) {
            if (!(mask & (1u << s)) || !bs.slots[s].active) continue;
            h = fnv1a64(&bs.slots[s].generation, sizeof(uint32_t), h);
            h = fnv1a64(&bs.slots[s].slot, sizeof(uint32_t), h);
        }
        return h;
    }
    static uint64_t addr_fingerprint(const DraftBatchShape& bs, uint32_t mask) {
        uint64_t h = 1469598103934665603ull;
        for (uint32_t s = 0; s < 8u; ++s) {
            if (!(mask & (1u << s)) || !bs.slots[s].active) continue;
            h = fnv1a64(&bs.slots[s].base_addr, sizeof(uint64_t), h);
        }
        return h;
    }
    static uint64_t width_fingerprint(const DraftBatchShape& bs, uint32_t mask) {
        uint64_t h = 1469598103934665603ull;
        for (uint32_t s = 0; s < 8u; ++s) if ((mask & (1u << s)) && bs.slots[s].active)
            h = fnv1a64(&bs.slots[s].width, sizeof(uint32_t), h);
        return h;
    }
    static bool addresses_match(const Entry& e, const DraftBatchShape& bs, uint32_t mask) {
        if (e.active_mask != mask) return false;
        for (uint32_t s = 0; s < 8u; ++s) {
            if (!(mask & (1u << s))) continue;
            if (!bs.slots[s].active) return false;
            if (e.slots[s].base_addr != bs.slots[s].base_addr) return false;
            if (e.slots[s].generation != bs.slots[s].generation || e.slots[s].width != bs.slots[s].width) return false;
        }
        return true;
    }
    void apply(Entry& e, const DraftBatchShape& bs, const DraftBatchState& st) {
        size_t k = 0;
        for (uint32_t l = 0; l < kDraftLayers; ++l)
            for (uint32_t s = 0; s < 8u; ++s) {
                if (!(e.active_mask & (1u << s)) || !bs.slots[s].active) continue;
                const SlotState& x = bs.slots[s];
                for (uint32_t i = 0; i < 10u; ++i) {
                    KernelCall& c = e.calls[k++];
                    c.args[0] = uint32_t(x.base_addr);
                    c.args[1] = uint32_t(x.base_addr >> 32);
                    c.args[2] = x.slot; c.args[3] = bs.rank; c.args[4] = x.width;
                    c.args[5] = st.pos + l; c.args[6] = st.bonus[s % 8u];
                    c.args[7] = st.tag + l + i; c.args[8] = x.generation;
                    c.args[9] = i == 0 ? 1u : 0u;
                    ++stats_.patches;
                }
            }
        e.last_checksum = hash_calls(e.calls);
    }
};

// Independent entry points let the harness vary draft and verify separately.
inline void verify_plan(const TrialFlags& flags, LaunchReplayCache& cache, const PlanShape& shape,
                        const PlanState& state, const std::vector<uint64_t>& generations, BuiltPlan& out) {
    if (flags.d03) cache.prepare(shape,state,generations,out);
    else build_plan_fresh(shape,state,out);
}
inline void draft_plan(const TrialFlags& flags, MultiSlotDraftReplay& cache, const DraftBatchShape& shape,
                       const DraftBatchState& state, BuiltPlan& out) {
    if (flags.d03) cache.dispatch(shape,state,out);
    else build_draft_fresh(shape,state,out);
}
}  // namespace vegajet::hy41::trials
