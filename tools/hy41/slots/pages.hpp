// SPDX-License-Identifier: AGPL-3.0-only
// One native sparse layer, three rank pools. A single scheduler owns all
// mutations. Asynchronous copy workers may only access sealed read leases.
#pragma once
#include "packed_rows.hpp"

#include <atomic>
#include <map>
#include <memory>
#include <optional>
#include <tuple>

namespace vegajet::hy41::slots {
struct Identity final {};
using Scope = std::shared_ptr<const Identity>;  // trusted caller grants the same object for a private fork
struct Handle {
    uint32_t slot;
    uint64_t generation;
    Scope bank, tenant;
    bool operator==(const Handle&) const = default;
};

class Pages {
    struct Budget {
        std::array<uint32_t, kCards> limit;
        std::array<std::atomic<uint32_t>, kCards> used{};
        explicit Budget(std::array<uint32_t, kCards> b): limit(b) {}
    };
    struct Frame {
        std::shared_ptr<Budget> owner;
        uint32_t rank;
        Bytes data;
        Frame(std::shared_ptr<Budget> pool, uint32_t r, size_t bytes):
            owner(std::move(pool)), rank(r), data(bytes) {
            ++owner->used[r];
        }
        Frame(const Frame&) = delete;
        ~Frame() { --owner->used[rank]; }
    };
    struct Page {
        std::array<std::shared_ptr<Frame>, kCards> replicas;
        uint32_t owner;
    };
    using Sealed = std::shared_ptr<const Page>;
    struct Session {
        Scope scope;
        uint64_t generation = 0, version = 0;
        uint32_t rows = 0;
        std::vector<Sealed> pages;
    };
    const uint32_t page_, hot_, limit_;
    const far::Format format_;
    const size_t record_, bytes_;
    const bool pooled_;
    std::shared_ptr<Budget> budget_;
    std::vector<Session> sessions_;
    uint64_t generation_ = 0;
    Scope bank_ = std::make_shared<Identity>();

    static bool same(const Scope& a, const Scope& b) {
        return a && b && a == b && !a.owner_before(b) && !b.owner_before(a);
    }
    const Session& get(Handle h) const {
        if (!live(h)) throw std::invalid_argument("stale slot");
        return sessions_[h.slot];
    }
    std::shared_ptr<Page> allocate(uint32_t p, const Page* old = nullptr) {
        auto owner = locate(p * (page_ / kPool), page_ / kPool, hot_ / kPool).owner;
        if (pooled_ && owner != kCards) {
            // Largest remaining page pool, with native owner winning equal counts.
            const auto room = [&](uint32_t r) { return budget_->limit[r] - budget_->used[r].load(); };
            for (uint32_t r = 0; r < kCards; ++r)
                if (room(r) > room(owner)) owner = r;
        }
        auto page = std::make_shared<Page>();
        page->owner = owner;
        for (uint32_t r = 0; r < kCards; ++r) {
            if (owner != kCards && owner != r) continue;
            if (budget_->used[r] >= budget_->limit[r]) return {};
            auto frame = std::make_shared<Frame>(budget_, r, bytes_);
            if (old) {
                const auto source = old->owner == kCards ? r : old->owner;
                frame->data = old->replicas[source]->data;
            }
            page->replicas[r] = std::move(frame);
        }
        return page;
    }
    void apply(Page& page, uint32_t pos, uint32_t rows, Input data) const {
        // [pos,pos+rows) lies inside a single page. 'data' begins at pool(pos).
        uint32_t n = 0;
        for (uint32_t i = pos / kPool; i < (pos + rows + kPool - 1) / kPool; ++i) {
            const auto lo = std::max(pos, i * kPool) - i * kPool;
            const auto hi = std::min(pos + rows, (i + 1) * kPool) - i * kPool;
            for (auto& f : page.replicas)
                if (f) copy_lanes(Output(f->data).subspan(i * record_, record_),
                                  data.subspan(n * record_, record_), format_, lo, hi);
            ++n;
        }
    }

public:
    class Pending {
        friend class Pages;
        Handle handle_{};
        uint64_t version_{};
        uint32_t pos_{}, rows_{}, required_{};
        std::shared_ptr<Budget> domain_;
        std::vector<std::shared_ptr<Page>> dirty_;
        Pending() = default;
    public:
        Pending(Pending&&) = default;
        Pending& operator=(Pending&&) = default;
        uint32_t required() const { return required_; }
    };
    struct Selection { Handle handle; uint32_t pool; };
    class Lease;
    class Fetched {
        friend class Lease;
        friend class Pages;
        Scope ticket_;
        Bytes data_;
        Fetched(Scope ticket, size_t bytes): ticket_(std::move(ticket)), data_(bytes) {}
    public:
        Fetched(Fetched&&) = default;
        Fetched& operator=(Fetched&&) = default;
    };
    class Lease {
        friend class Pages;
        struct Slice { std::shared_ptr<const Frame> source; size_t offset; };
        struct Destination { Handle handle; uint64_t version; size_t source; };
        std::shared_ptr<Budget> domain_;
        std::vector<Slice> unique_;
        std::vector<Destination> order_;
        size_t record_, remote_ = 0;
        Scope ticket_ = std::make_shared<Identity>();
        Lease(std::shared_ptr<Budget> domain, size_t record): domain_(std::move(domain)), record_(record) {}
    public:
        // The worker touches only captured, immutable frames. Its result has no
        // access to any reused slot until finish() checks the generation below.
        Fetched fetch() const {
            Fetched buffer(ticket_, unique_.size() * record_);
            size_t dst = 0;
            for (const auto& x : unique_) {
                std::memcpy(buffer.data_.data() + dst, x.source->data.data() + x.offset, record_);
                dst += record_;
            }
            return buffer;
        }
        size_t remote_bytes() const { return remote_; }
        size_t unique_bytes() const { return unique_.size() * record_; }
        size_t ordered_bytes() const { return order_.size() * record_; }
    };

    Pages(uint32_t slots, uint32_t context, uint32_t page_tokens, uint32_t replicated_far_tokens,
          std::array<uint32_t, kCards> rank_pages, bool pooled = false)
        : page_(page_tokens), hot_(replicated_far_tokens), limit_(context - kTopPositions),
          format_(format_for(context)), record_(far::record(format_)), bytes_((page_ / kPool) * record_),
          pooled_(pooled), budget_(std::make_shared<Budget>(rank_pages)) {
        if (slots == 0 || slots > 8 || context <= kTopPositions || context > kMaxContext ||
            context % kPool || !(page_ == 64 || page_ == 128 || page_ == 256) ||
            hot_ > limit_ || hot_ % page_)
            throw std::invalid_argument("invalid HY41 page geometry");
        sessions_.resize(slots);
    }
    Pages(const Pages&) = delete;
    Pages& operator=(const Pages&) = delete;
    bool live(Handle h) const {
        return same(h.bank, bank_) && h.slot < sessions_.size() && same(h.tenant, sessions_[h.slot].scope) &&
               sessions_[h.slot].generation == h.generation;
    }
    uint32_t rows(Handle h) const { return get(h).rows; }
    uint32_t used(uint32_t rank) const { return budget_->used.at(rank).load(); }
    Handle acquire(uint32_t slot, Scope scope) {
        if (slot >= sessions_.size() || !scope || sessions_[slot].scope || generation_ == UINT64_MAX)
            throw std::invalid_argument("invalid slot acquisition");
        auto& s = sessions_[slot];
        s.pages.reserve(ceil_div(limit_, page_));
        s.scope = std::move(scope);
        s.generation = ++generation_;
        return {slot, generation_, bank_, s.scope};
    }
    bool release(Handle h) {
        if (!live(h)) return false;
        sessions_[h.slot] = {};
        return true;
    }
    // Private fork, never an implicit cross-tenant hit. The scheduler must
    // verify token identity and fork the corresponding index/ring state too.
    bool fork(Handle h, Handle child) {
        if (!live(h) || !live(child) || h == child) return false;
        auto& src = sessions_[h.slot];
        auto& dst = sessions_[child.slot];
        if (dst.rows || !same(src.scope, dst.scope)) return false;
        dst.pages = src.pages;
        dst.rows = src.rows;
        ++dst.version;
        return true;
    }

    // One writer epoch spans at most a full page of reader input or one draft
    // block. On exhaustion, all staged frames are relinquished; no visible writes.
    std::optional<Pending> stage(Handle h, uint32_t rows, Input records) {
        auto& s = get(h);
        if (!rows || rows > page_ || rows > limit_ - s.rows ||
            records.size() != size_t(ceil_div(s.rows % kPool + rows, kPool)) * record_)
            throw std::invalid_argument("invalid or over-limit write");
        Pending w;
        w.handle_ = h;
        w.version_ = s.version;
        w.pos_ = s.rows;
        w.rows_ = rows;
        w.domain_ = budget_;
        for (uint32_t pos = s.rows; pos < s.rows + rows;) {
            const auto index = pos / page_, within = pos % page_;
            auto page = allocate(index, within ? s.pages.at(index).get() : nullptr);
            if (!page) return std::nullopt;
            const auto take = std::min(s.rows + rows - pos, page_ - within);
            apply(*page, within, take, records.subspan((pos / kPool - s.rows / kPool) * record_));
            w.required_ |= page->owner == kCards ? (1u << kCards) - 1 : 1u << page->owner;
            w.dirty_.push_back(std::move(page));
            pos += take;
        }
        return w;
    }
    // Publish only the accepted prefix of a completed epoch. Erase every
    // rejected byte, including residues in shared Q5 nibbles and high bits.
    bool publish(Pending& w, uint32_t completed_ranks, uint32_t keep) {
        if (w.domain_ != budget_ || !live(w.handle_) || w.dirty_.empty() ||
            keep > w.rows_ || completed_ranks != w.required_) return false;
        auto& s = sessions_[w.handle_.slot];
        if (s.version != w.version_ || s.rows != w.pos_) return false;
        const auto end = w.pos_ + keep;
        if (keep && keep < w.rows_ && end % page_) {
            auto& tail = *w.dirty_.at(end / page_ - w.pos_ / page_);
            const auto within = end % page_;
            apply(tail, within, page_ - within, Bytes(bytes_, 0));
        }
        for (uint32_t i = w.pos_ / page_; keep && i * page_ < end; ++i) {
            auto& page = w.dirty_.at(i - w.pos_ / page_);
            if (i < s.pages.size()) s.pages[i] = std::move(page);
            else s.pages.push_back(std::move(page));
        }
        s.rows = end;
        ++s.version;
        w.dirty_.clear();
        return true;
    }

    // Requests can come from independent slots. Coalescing keys on the physical
    // frame, never a merely matching logical page number, preserves isolation.
    Lease prepare(std::span<const Selection> selected, uint32_t rank, bool coalesce = true) const {
        if (rank >= kCards || selected.size() > 32 * kTopPools)
            throw std::invalid_argument("invalid gather shape");
        Lease out(budget_, record_);
        std::map<std::pair<uintptr_t, size_t>, size_t> by_record;
        for (const auto& q : selected) {
            const auto& s = get(q.handle);
            if (q.pool >= (s.rows + kPool - 1) / kPool) throw std::out_of_range("unpublished record");
            const auto& page = *s.pages.at(q.pool / (page_ / kPool));
            const uint32_t owner = page.owner == kCards ? rank : page.owner;
            const auto& f = page.replicas[owner];
            const size_t off = (q.pool % (page_ / kPool)) * record_;
            size_t index = out.unique_.size();
            if (coalesce)
                index = by_record.emplace(std::pair{reinterpret_cast<uintptr_t>(f.get()), off}, index).first->second;
            if (index == out.unique_.size()) {
                out.unique_.push_back({f, off});
                if (rank != owner) out.remote_ += record_;
            }
            out.order_.push_back({q.handle, s.version, index});
        }
        return out;
    }
    // The transfer ticket binds an immutable payload to its exact lease.
    // Validate all destinations before publishing anything to a reused slot.
    std::optional<Bytes> finish(const Lease& lease, const Fetched& transfer) const {
        if (lease.domain_ != budget_ || !same(lease.ticket_, transfer.ticket_) ||
            transfer.data_.size() != lease.unique_bytes()) return {};
        const Input buffer(transfer.data_);
        for (const auto& d : lease.order_)
            if (!live(d.handle) || sessions_[d.handle.slot].version != d.version) return {};
        Bytes ordered(lease.ordered_bytes());
        size_t dst = 0;
        for (const auto& d : lease.order_) {
            std::memcpy(ordered.data() + dst, buffer.data() + d.source * record_, record_);
            dst += record_;
        }
        return ordered;
    }
};
}  // namespace vegajet::hy41::slots
