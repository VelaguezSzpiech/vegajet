// SPDX-License-Identifier: AGPL-3.0-only
// M03, diagnostic variant. Keep the existing replicated slot-zero reader.
// Rotate complete packed sparse layers of the three other slots across TP3.
// No change to pack, scan, index, gather or attention numerics.
#pragma once
#include "native_batch.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace vegajet::hy41::slots {
class LayerStripes {
public:
    static constexpr uint32_t width = 4;
    static constexpr uint32_t context = 262144;
    static constexpr uint32_t format = far::kFar8;
    static constexpr uint64_t layer_bytes = far::packed_bytes(context, format);
    static constexpr uint64_t record_bytes = far::record(format);
    static constexpr uint64_t local_skip = kSparseLayers * layer_bytes;
    static constexpr uint64_t peer_bytes = local_skip * (width - 1) / kCards;
    static constexpr uint64_t waste_bytes = aligned(record_bytes) * kSparseLayers * (width - 1) * 2 / kCards;
    static_assert(kCards == 3 && kSparseLayers == 12 && !(layer_bytes % 4096));
    static_assert(layer_bytes <= (512ULL << 20));
    static_assert(peer_bytes == 1853964288ULL);
    static_assert(waste_bytes == 61440ULL);

    static uint32_t owner(uint32_t slot, uint32_t layer) {
        if (slot < 1 || slot >= width || layer >= kLayers || !is_sparse(layer))
            throw std::invalid_argument("invalid packed stripe");
        uint32_t ordinal = 0;
        for (uint32_t l = 0; l < layer; ++l) ordinal += is_sparse(l);
        return (ordinal + slot - 1u) % kCards;
    }
    static uint64_t local_bytes() {
        return (width - 1) * (NativeState(context).bytes() - local_skip) + waste_bytes;
    }
    static uint64_t total_extra() { return local_bytes() + peer_bytes; }
    static void charge(Room& room) {
        for (uint32_t c = 0; c < kCards; ++c) {
            room.add(c, "private local KV and pack scratch", local_bytes());
            room.add(c, "TP3 packed layer stores", peer_bytes);
        }
    }

    // One BO per packed layer (147.34 MiB) with production peer mapping,
    // lifetime tracking and physical ownership. Never expose the weight arena.
    template<class Allocate>
    void prepare(Allocate alloc) {
        if (prepared_ || failed_) throw std::logic_error("one preparation per process");
        failed_ = true;
        std::array<uint64_t, kCards> charged{};
        for (uint32_t m = 1; m < width; ++m)
            for (uint32_t l = 0; l < kLayers; ++l) if (is_sparse(l)) {
                const auto c = owner(m, l);
                const auto va = alloc(c, m, l, layer_bytes);
                if (!va || va % 4096 || va > UINT64_MAX - layer_bytes || overlaps(va, layer_bytes))
                    throw std::invalid_argument("invalid mapped packed region");
                home_[m][l] = va;
                charged[c] += layer_bytes;
            }
        for (auto v : charged) if (v != peer_bytes) throw std::logic_error("imbalanced packed storage");
        failed_ = false;
        prepared_ = true;
    }

    uint64_t home(uint32_t m, uint32_t l) const {
        (void)owner(m, l);
        if (!prepared_ || failed_) throw std::logic_error("incomplete peer mapping");
        return home_[m][l];
    }

    template<class Known, class Clear>
    void register_rank(uint32_t c, Known known, Clear clear) {
        if (c >= kCards || registered_[c] || !prepared_ || failed_)
            throw std::logic_error("rank registration out of order");
        failed_ = true;
        for (uint32_t m = 1; m < width; ++m)
            for (uint32_t l = 0; l < kLayers; ++l) if (is_sparse(l)) {
                known(home_[m][l], layer_bytes);
                if (owner(m, l) == c) clear(home_[m][l], layer_bytes);
            }
        registered_[c] = true;
        failed_ = false;
    }

    // Only the shared regions are rebound. Native scratch, region/selection
    // buffers, weights, result ring and the step inputs stay where they were.
    template<class Get>
    void bind(uint32_t c, uint32_t m, StepBuffers& b, far::Buffers& f, Get get) {
        if (c >= kCards || !m || m >= width || !registered_[c] || bound_[c][m] || failed_ ||
            b.capacity != context || f.context != context || f.format != format)
            throw std::invalid_argument("striped binding mismatch");
        failed_ = true;
        uint64_t charged = 0;
        uint32_t next = 0;
        const auto place = [&](const char* name, uint64_t bytes) -> uint64_t {
            if (!RowAlloc::shared(name)) return 0;
            if (std::string_view(name) == "far packed") {
                while (next < kLayers && !is_sparse(next)) ++next;
                if (next >= kLayers || bytes != layer_bytes) throw std::logic_error("packed span count");
                const uint32_t l = next++;
                if (owner(m, l) != c) {
                    const auto va = get("nonowner pack scratch", record_bytes);
                    keep_local(va, record_bytes);
                    scratch_[c][m][l] = va;
                    charged += aligned(record_bytes);
                }
                return home_[m][l];
            }
            const auto va = get(name, bytes);
            keep_local(va, bytes);
            charged += aligned(bytes);
            return va;
        };
        auto s = alloc_step(place, context, kLayers, false, true);
        auto p = far::alloc(place, context, format, kLayers);
        if (charged != local_bytes() / (width - 1)) throw std::logic_error("striped local room drift");
        for (uint32_t l = 0; l < kLayers; ++l) {
            if (is_sparse(l) && p.packed[l] != home_[m][l]) throw std::logic_error("packed layer mismatch");
            b.window[l] = s.window[l];
            b.sparse[l] = s.sparse[l];
            b.raw[l] = s.raw[l];
            b.keys[l] = s.keys[l];
            b.screen[l] = s.screen[l];
            f.packed[l] = p.packed[l];
        }
        f.stage = p.stage;
        stage_[c][m] = f.stage;
        bound_[c][m] = true;
        failed_ = false;
    }

    // A cold prefill produces identical replicated packed rows. Save only
    // the local owner's copy. No host-to-peer writes or peer-to-peer races.
    bool copy_on_rank(uint32_t c, uint32_t m, const CopyKA& op) const {
        if (c >= kCards || !m || m >= width || !bound_[c][m] || failed_ || !op.words ||
            op.words > (4ull << 20) / 4 || op.dst > UINT64_MAX - 4 * op.words ||
            op.src > UINT64_MAX - 4 * op.words || overlaps(op.src, 4 * op.words))
            throw std::invalid_argument("invalid prefill transfer");
        for (uint32_t l = 0; l < kLayers; ++l) if (is_sparse(l)) {
            const auto q = home_[m][l];
            if (op.dst >= q && op.dst - q <= layer_bytes - 4 * op.words) return owner(m, l) == c;
        }
        if (overlaps(op.dst, 4 * op.words)) throw std::invalid_argument("write outside owned stripe");
        return true;
    }

    // Transform merged private pack descriptors only after their per-slot
    // position patch. Keep the same launch on all ranks. Nonowners pack to a
    // private 1-record sink with identical low position bits. The stage tile
    // and lane selected by the native kernel are therefore unchanged.
    template<class Lists, class Check>
    std::vector<uint8_t> route(const RawBatch& batch, Lists& lists, Check check) const {
        if (failed_ || !prepared_ || batch.width() != width || !batch.prefill() ||
            batch.layout.context() != context || batch.done()) throw std::logic_error("invalid target pass");
        const size_t count = lists[0].size();
        if (!count) throw std::logic_error("empty launch list");
        for (uint32_t c = 0; c < kCards; ++c) {
            if (lists[c].size() != count) throw std::logic_error("uneven TP3 schedule");
            for (uint32_t m = 1; m < width; ++m)
                if (!bound_[c][m]) throw std::logic_error("missing slot binding");
        }
        std::vector<uint8_t> fences(count);
        uint8_t packed[kLayers]{}, gathered[kLayers]{};
        constexpr uint8_t all = (1u << width) - 1;
        for (size_t i = 0; i < count; ++i) {
            const auto& q = lists[0][i];
            const std::string_view name(q.x.kernel);
            const bool pack = name == "vj_hy41_far_pack";
            const bool gather = name == "vj_hy41_far_gather";
            for (uint32_t c = 1; c < kCards; ++c) {
                const auto& other = lists[c][i];
                const std::string_view other_name(other.x.kernel);
                if ((pack || gather || other_name == "vj_hy41_far_pack" ||
                     other_name == "vj_hy41_far_gather") &&
                    (name != other_name || q.row != other.row || q.rows != other.rows ||
                     q.x.layer != other.x.layer || q.barrier != other.barrier))
                    throw std::logic_error("inconsistent rank-local pack or gather");
            }
            if (!pack && !gather) continue;
            const uint32_t m = q.row, l = q.x.layer;
            if (m >= width || l >= kLayers || !is_sparse(l) || q.rows != 1 || !q.barrier)
                throw std::logic_error("non-scalar packed cache site");
            const uint8_t bit = 1u << m;
            if (pack) {
                if ((packed[l] & bit) || gathered[l]) throw std::logic_error("duplicate or late pack");
                packed[l] |= bit;
            } else {
                if (packed[l] != all || (gathered[l] & bit))
                    throw std::logic_error("incomplete producers or duplicate gather");
                if (!gathered[l]) fences[i] = 1;
                gathered[l] |= bit;
            }
            for (uint32_t c = 0; c < kCards; ++c) {
                auto& launch = lists[c][i].x;
                if (pack) {
                    far::PackKA a;
                    if (launch.bytes != sizeof a) throw std::invalid_argument("wrong pack ABI");
                    std::memcpy(&a, launch.ka, sizeof a);
                    if (a.rows != 1 || a.row || a.pos != batch.pos(m) || a.pos >= context ||
                        a.format != format || (m && (a.packed != home_[m][l] || a.stage != stage_[c][m])) ||
                        (!m && overlaps(a.packed, layer_bytes)))
                        throw std::invalid_argument("wrong pack position, slot or address");
                    if (m && owner(m, l) != c) {
                        a.packed = scratch_[c][m][l];
                        a.pos = kTopPositions + a.pos % kPool;
                        std::memcpy(launch.ka, &a, sizeof a);
                    }
                } else {
                    far::GatherKA a;
                    if (launch.bytes != sizeof a) throw std::invalid_argument("wrong gather ABI");
                    std::memcpy(&a, launch.ka, sizeof a);
                    if (a.format != format || a.pools != far::pools(context) ||
                        (m && a.packed != home_[m][l]) || (!m && overlaps(a.packed, layer_bytes)))
                        throw std::invalid_argument("wrong gather address or extent");
                }
                check(c, launch);
            }
        }
        for (uint32_t l = 0; l < kLayers; ++l)
            if (is_sparse(l) && (packed[l] != all || gathered[l] != all))
                throw std::logic_error("missing packed layer");
        return fences;
    }

private:
    uint64_t home_[width][kLayers]{}, scratch_[kCards][width][kLayers]{}, stage_[kCards][width]{};
    bool registered_[kCards]{}, bound_[kCards][width]{}, failed_ = false, prepared_ = false;
    std::map<uint64_t, uint64_t> locals_;
    bool overlaps(uint64_t addr, uint64_t bytes) const {
        if (!addr || !bytes || addr > UINT64_MAX - bytes) return true;
        for (const auto& row : home_) for (auto base : row)
            if (base && addr < base + layer_bytes && base < addr + bytes) return true;
        return false;
    }
    void keep_local(uint64_t addr, uint64_t bytes) {
        if (addr % 256 || overlaps(addr, bytes)) throw std::invalid_argument("invalid local buffer");
        const auto it = locals_.lower_bound(addr);
        if ((it != locals_.end() && addr + bytes > it->first) ||
            (it != locals_.begin() && std::prev(it)->second > addr))
            throw std::invalid_argument("overlapping slot-local buffers");
        locals_.emplace(addr, addr + bytes);
    }
};
}  // namespace vegajet::hy41::slots
