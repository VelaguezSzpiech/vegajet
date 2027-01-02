// SPDX-License-Identifier: AGPL-3.0-only
// In-process snapshots scoped to one immutable pack configuration. Disk import
// is deliberately separate. Queue owners must quiesce a slot before capture
// and restore into a fresh, private destination before publishing it.
#pragma once
#include "native_state.hpp"

#include <list>
#include <openssl/evp.h>
#include <optional>

namespace vegajet::hy41::slots {
enum class Retention { lru, saved_time_per_byte, second_use };
enum class Resume { read_tail, refresh_last_target, resume_draft };

inline uint32_t replay_cut(uint32_t tokens) {
    return tokens > 128 ? ((tokens - 1) / 128) * 128 : 0;
}

// At a far position the five accepted-row draft regions must match the hidden
// head. Copying just the target ring cannot restore the draft.
constexpr uint64_t anchor_bytes(uint32_t rows) {
    return kDim * sizeof(float) + (rows > kTopPositions ? 5 * far::kRegionBytes : 0);
}
struct Anchor {
    uint32_t bonus = 0;
    std::array<uint32_t, kCards> best_bits{};
    std::array<Bytes, kCards> heads_and_regions;
};

class Checkpoints {
    struct Frame {
        uint32_t rank;
        NativeSpan span;
        Bytes data;
    };
    using Digest = std::array<unsigned char, 32>;
    struct Image {
        Scope owner;
        std::vector<uint32_t> ids;  // also contains the Engram predecessor tokens
        std::optional<Anchor> anchor;
        std::vector<Frame> frames;
        uint64_t bytes = 0, saved_us = 0;
        Digest digest{};
    };
    template<typename Stop>
    static bool digest(const Image& image, Digest& result, Stop stop) {
        using Ctx = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>;
        Ctx ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
        if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) return false;
        const auto add = [&](const void* data, size_t length) {
            return EVP_DigestUpdate(ctx.get(), data, length) == 1;
        };
        if (!add(image.ids.data(), image.ids.size() * sizeof(uint32_t))) return false;
        if (image.anchor) {
            const auto& a = *image.anchor;
            if (!add(&a.bonus, sizeof(a.bonus)) || !add(a.best_bits.data(), sizeof(a.best_bits))) return false;
            for (const auto& head : a.heads_and_regions)
                if (!add(head.data(), head.size())) return false;
        }
        for (const auto& f : image.frames) {
            if (stop() || !add(&f.rank, sizeof(f.rank)) ||
                !add(&f.span.offset, sizeof(f.span.offset)) || !add(&f.span.bytes, sizeof(f.span.bytes)) ||
                !add(f.data.data(), f.data.size())) return false;
        }
        unsigned length = 0;
        return EVP_DigestFinal_ex(ctx.get(), result.data(), &length) == 1 && length == result.size();
    }
    // Only one scheduler manipulates this list. Lease holders can copy a
    // snapshot while its entry remains pinned and charged to the cache.
    std::list<std::shared_ptr<const Image>> entries_;
    std::list<std::weak_ptr<const Identity>> seen_;
    const NativeState layout_;
    const size_t max_entries_;
    const uint64_t limit_;
    const Retention policy_;
    uint64_t resident_ = 0;
    static bool same(const Scope& a, const Scope& b) {
        return a && b && a == b && !a.owner_before(b) && !b.owner_before(a);
    }
    bool consider(const Scope& scope) {
        if (policy_ != Retention::second_use) return true;
        seen_.remove_if([](const auto& k) { return k.expired(); });
        const auto it = std::find_if(seen_.begin(), seen_.end(),
                                    [&](const auto& s) { return same(s.lock(), scope); });
        const bool repeat = it != seen_.end();
        if (repeat) seen_.erase(it);
        seen_.push_front(scope);
        if (seen_.size() > 2 * max_entries_) seen_.pop_back();
        return repeat;
    }
    bool reserve(uint64_t bytes) {
        if (bytes > limit_) return false;
        while (entries_.size() >= max_entries_ || resident_ > limit_ - bytes) {
            auto victim = entries_.end();
            long double low = 0;
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (it->use_count() > 1) continue;
                const long double score = static_cast<long double>((*it)->saved_us) / (*it)->bytes;
                if (victim == entries_.end() || (policy_ == Retention::saved_time_per_byte && score < low)) {
                    low = score;
                    victim = it;
                }
            }
            if (victim == entries_.end()) return false;
            resident_ -= (*victim)->bytes;
            entries_.erase(victim);
        }
        return true;
    }

public:
    class Restore {
        friend class Checkpoints;
        std::shared_ptr<const Image> image_;
        Handle destination_;
        Resume mode_;
        Restore(std::shared_ptr<const Image> image, Handle handle, Resume mode):
            image_(std::move(image)), destination_(std::move(handle)), mode_(mode) {}
    public:
        uint32_t rows() const { return static_cast<uint32_t>(image_->ids.size()); }
        uint64_t bytes() const { return image_->bytes; }
        Resume mode() const { return mode_; }
        // Write must target staging storage private to this epoch. Only the
        // final callback may make state live. A late cancellation discards it.
        template<typename Write, typename Stop, typename Publish>
        bool restore(Write write, Stop stop, Publish publish) const {
            Digest check;
            if (!digest(*image_, check, stop) || check != image_->digest) return false;
            for (const auto& f : image_->frames)
                if (stop() || !write(destination_, f.rank, f.span, Input(f.data))) return false;
            if (stop()) return false;
            const auto* anchor = mode_ == Resume::resume_draft ? &image_->anchor.value() : nullptr;
            return publish(destination_, std::span<const uint32_t>(image_->ids), mode_, anchor);
        }
    };

    Checkpoints(uint32_t context, size_t max_entries, uint64_t bytes, Retention policy):
        layout_(context), max_entries_(max_entries), limit_(bytes), policy_(policy) {
        if (!max_entries || max_entries > 1024 || !bytes)
            throw std::invalid_argument("invalid HY41 checkpoint quota");
    }
    Checkpoints(const Checkpoints&) = delete;
    Checkpoints& operator=(const Checkpoints&) = delete;

    size_t count() const { return entries_.size(); }
    uint64_t resident() const { return resident_; }
    uint64_t payload(uint32_t rows, bool anchor) const {
        if (rows == 0 || rows >= layout_.context()) throw std::invalid_argument("invalid cut");
        uint64_t n = uint64_t(rows) * sizeof(uint32_t);
        for (uint32_t r = 0; r < kCards; ++r) {
            layout_.walk(rows, r, [&](NativeSpan s) { n += s.bytes; return true; });
            if (anchor) n += anchor_bytes(rows) + sizeof(uint32_t);
        }
        return n + (anchor ? sizeof(uint32_t) : 0);
    }
    template<typename Read, typename Stop>
    bool save(Scope scope, std::span<const uint32_t> ids, const Anchor* anchor, uint64_t saved_us,
              Read read, Stop stop) {
        if (!scope || ids.empty() || ids.size() >= layout_.context() ||
            std::ranges::any_of(ids, [](uint32_t id) { return id >= kVocab; })) return false;
        const auto n = static_cast<uint32_t>(ids.size());
        if (anchor) {
            if (anchor->bonus >= kVocab) return false;
            for (uint32_t r = 0; r < kCards; ++r)
                if (anchor->heads_and_regions[r].size() != anchor_bytes(n) ||
                    (anchor->best_bits[r] & 0x7f800000u) == 0x7f800000u) return false;
        }
        if (stop() || !consider(scope)) return false;
        const auto bytes = payload(n, anchor != nullptr);
        for (const auto& other : entries_)
            if (same(other->owner, scope) && other.use_count() > 1) return false;
        if (bytes > limit_) return false;
        // A superseded private cut is always a better victim than another tenant.
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (!same((*it)->owner, scope)) { ++it; continue; }
            resident_ -= (*it)->bytes;
            it = entries_.erase(it);
        }
        if (!reserve(bytes)) return false;
        auto image = std::make_shared<Image>();
        image->owner = scope;
        image->ids.assign(ids.begin(), ids.end());
        image->bytes = bytes;
        image->saved_us = saved_us;
        if (anchor) image->anchor = *anchor;
        for (uint32_t r = 0; r < kCards; ++r) {
            if (!layout_.chunks(n, r, [&](NativeSpan s) {
                    if (stop()) return false;
                    Frame f{r, s, Bytes(s.bytes)};
                    if (!read(r, s, Output(f.data))) return false;
                    image->frames.push_back(std::move(f));
                    return true;
                })) return false;
        }
        if (!digest(*image, image->digest, stop) || stop()) return false;
        entries_.push_back(std::move(image));
        resident_ += bytes;
        return true;
    }

    std::optional<Restore> lookup(const Scope& scope, std::span<const uint32_t> prompt,
                                  Handle destination, uint32_t live_rows = 0) {
        if (prompt.size() >= layout_.context() || !same(scope, destination.tenant) || !destination.bank ||
            !destination.generation) return {};
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            const auto& im = *it;
            if (!same(im->owner, scope) || im->ids.size() <= live_rows || im->ids.size() > prompt.size() ||
                !std::equal(im->ids.begin(), im->ids.end(), prompt.begin())) continue;
            const auto mode = im->ids.size() < prompt.size() ? Resume::read_tail :
                              im->anchor ? Resume::resume_draft : Resume::refresh_last_target;
            entries_.splice(entries_.end(), entries_, it);
            return Restore(im, destination, mode);
        }
        return {};
    }
};
}  // namespace vegajet::hy41::slots
