// SPDX-License-Identifier: AGPL-3.0-only
// P01-P04. A single engine owner calls next() only between fully fenced
// device transactions. The pipe reader can enqueue and cancel while a
// transaction is in flight. No callback may recycle a leased physical row.
#pragma once
#include "core/hy41_layout.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace vegajet::hy41::slots {
struct StreamRequest {
    uint64_t id = 0;
    uint32_t first = 0, budget = 0;
    std::vector<uint32_t> tokens, stop;
    bool cancelled = false;
    uint32_t made() const { return uint32_t(tokens.size()) - first; }
    uint32_t cached() const { return std::max(first, uint32_t(tokens.size() - 1)); }
};

struct RowTicket {
    uint64_t id = 0, generation = 0;
    uint32_t slot = 0;
    bool operator==(const RowTicket&) const = default;
};

enum class Task { idle, prefill, transfer, decode };
struct Lease {
    uint64_t epoch = 0;
    Task task = Task::idle;
    std::array<RowTicket,4> rows{};
    uint32_t count = 0, target = 0;
    bool operator==(const Lease&) const = default;
};
enum class Notice { accept, reject, start, move, token, length, stop, cancelled };
struct Completion {
    Notice kind;
    RowTicket ticket;
    uint32_t total = 0, token = 0, row = 0;
};

class SlotOwner {
    struct Slot {
        uint64_t generation = 0;
        std::optional<StreamRequest> req;
    };
    static constexpr uint32_t no_slot = 4;
    uint32_t capacity_;
    std::array<Slot,4> slots_;
    std::deque<StreamRequest> waiting_;
    std::vector<Completion> events_;
    Lease lease_;
    uint64_t epoch_ = 0, last_ = 0;
    bool yield_ = false, poison_ = false;

    [[noreturn]] void fault(const char* reason) {
        poison_ = true;
        throw std::logic_error(reason);
    }
    void check(const Lease& lease, Task task) {
        if (poison_ || lease.task != task || lease_ != lease) fault("stale or duplicate slot transaction");
        for (uint32_t m=0;m<lease.count;++m)
            if (ticket(lease.rows[m].slot) != lease.rows[m]) fault("stale slot lease");
    }
    static uint64_t advance(uint64_t& serial) {
        if (serial == UINT64_MAX) throw std::overflow_error("slot epoch exhaustion");
        return ++serial;
    }
    void begin(Task kind) {
        lease_ = {};
        lease_.task = kind;
        lease_.epoch = advance(epoch_);
    }
    void done(uint32_t s, Notice cause) {
        events_.push_back({cause,ticket(s),slots_[s].req->made()});
        slots_[s].req.reset();
    }
    void sweep() {
        for (uint32_t s=0; s<capacity_; ++s)
            if (slots_[s].req && slots_[s].req->cancelled) done(s,Notice::cancelled);
    }
public:
    static constexpr uint32_t max_pending = 12;
    static constexpr uint32_t context = 262144;
    explicit SlotOwner(uint32_t capacity): capacity_(capacity) {
        if (capacity!=2 && capacity!=4) throw std::invalid_argument("unsupported private capacity");
    }
    uint32_t capacity() const { return capacity_; }
    uint32_t pending() const { return uint32_t(waiting_.size()); }
    const StreamRequest& front() const {
        if (waiting_.empty()) throw std::logic_error("empty slot queue");
        return waiting_.front();
    }
    bool poisoned() const { return poison_; }
    bool occupied(uint32_t s) const { return s<capacity_ && slots_[s].req.has_value(); }
    const StreamRequest& request(uint32_t s) const {
        if (!occupied(s)) throw std::logic_error("unoccupied slot");
        return *slots_[s].req;
    }
    RowTicket ticket(uint32_t s) const { return {request(s).id,slots_[s].generation,s}; }
    std::vector<Completion> drain() { return std::exchange(events_,{}); }

    bool enqueue(StreamRequest q) {
        if (poison_) fault("poisoned queue");
        if (!q.id || q.id<=last_) fault("ambiguous request sequence");
        last_ = q.id;
        // Restrict this diagnostic to the existing long-prompt Q8 reader.
        // Ineligible input receives a terminal error before any model work.
        if (q.first != q.tokens.size() || q.first <= kTopPositions || q.first >= context ||
            !q.budget || q.budget > context-q.first || q.cancelled ||
            q.stop.empty() || q.stop.size()>4 || pending() == max_pending ||
            !std::ranges::all_of(q.stop, [](uint32_t t){return t<kVocab;}) ||
            !std::ranges::all_of(q.tokens, [](uint32_t t){return t<kVocab;})) {
            events_.push_back({Notice::reject,{q.id,0,no_slot}});
            return false;
        }
        q.tokens.reserve(q.first+q.budget);
        events_.push_back({Notice::accept,{q.id,0,no_slot}});
        waiting_.push_back(std::move(q));
        return true;
    }

    bool cancel(uint64_t id) {
        if (poison_) fault("poisoned cancellation");
        if (!id || id>last_) fault("invalid cancellation");
        for (auto& s : slots_) if (s.req && s.req->id==id) {
            s.req->cancelled = true;
            return true;
        }
        auto it = std::find_if(waiting_.begin(),waiting_.end(),[&](const auto& q){return q.id==id;});
        if (it==waiting_.end()) return false;
        waiting_.erase(it);
        events_.push_back({Notice::cancelled,{id,0,no_slot}});
        return true;
    }

    Lease next() {
        if (poison_ || lease_.task!=Task::idle) fault("slot transaction already outstanding");
        sweep();
        uint32_t vacancy = no_slot, active = 0;
        for (uint32_t s=0; s<capacity_; ++s) {
            if (occupied(s)) ++active;
            else vacancy=s;  // leave slot 0 available to the reader where possible
        }
        if (!waiting_.empty() && vacancy!=no_slot && (!active || !yield_)) {
            if (occupied(0)) {
                // Keep the outgoing row leased through the copy fence. The
                // reader owns slot zero, so relocate its active session first.
                begin(Task::transfer);
                lease_.rows[0]=ticket(0);
                lease_.target=vacancy;
            } else {
                begin(Task::prefill);
                auto& slot=slots_[vacancy];
                advance(slot.generation);
                slot.req.emplace(std::move(waiting_.front()));
                waiting_.pop_front();
                lease_.rows[0]=ticket(vacancy);
                lease_.target=vacancy;
            }
            lease_.count=1;
        } else if (active) {
            begin(Task::decode);
            for (uint32_t s=0; s<capacity_; ++s)
                if (occupied(s)) lease_.rows[lease_.count++]=ticket(s);
        }
        return lease_;
    }

    void moved(const Lease& action) {
        check(action,Task::transfer);
        const uint32_t dest=action.target;
        if (!dest || occupied(dest)) fault("invalid relocation");
        auto& dst=slots_[dest];
        advance(dst.generation);
        dst.req.emplace(std::move(*slots_[0].req));
        slots_[0].req.reset();
        events_.push_back({Notice::move,ticket(dest),dst.req->made()});
        lease_={};
        sweep();
    }
    void loaded(const Lease& action) {
        check(action,Task::prefill);
        const auto s=action.target;
        if (!request(s).cancelled) events_.push_back({Notice::start,ticket(s)});
        // Do not admit a continuous sequence of readers ahead of an active
        // decoder. First token follows every prompt, even on cancelled loads.
        yield_=true;
        lease_={};
        sweep();
    }

    uint32_t width() const {
        if (lease_.task!=Task::decode || poison_) throw std::logic_error("no active pass");
        return lease_.count;
    }
    uint32_t slot(uint32_t m) const {
        if (m>=width()) throw std::out_of_range("row exceeds active width");
        return lease_.rows[m].slot;
    }
    uint32_t pos(uint32_t m) const { return uint32_t(request(slot(m)).tokens.size()-1); }
    int64_t previous(uint32_t m, uint32_t delta) const {
        if (!delta || delta>2) throw std::invalid_argument("invalid Engram lag");
        return request(slot(m)).tokens.at(pos(m)-delta);
    }
    std::vector<uint32_t> inputs() const {
        std::vector<uint32_t> result;
        for (uint32_t m=0;m<width();++m) result.push_back(request(slot(m)).tokens.back());
        return result;
    }
    template<class Row> void commit(const Lease& action, std::span<const Row> results) {
        check(action,Task::decode);
        if (results.size()!=width()) fault("incomplete all-rank completion");
        // Verify all slots before appending any token, even when cancelled.
        for (const auto& q : results) {
            uint32_t top=0;
            for (uint32_t c=0;c<kCards;++c) {
                const auto part=vocab_range(c);
                if (q.id[c]<part.begin || q.id[c]-part.begin>=part.count || !std::isfinite(q.v[c]))
                    fault("invalid private rank result");
                if (q.v[c]>q.v[top]) top=c;
            }
            if (q.best!=q.id[top]) fault("private rank vote mismatch");
        }
        for (uint32_t m=0; m<width(); ++m) {
            const auto s=slot(m);
            auto& q=*slots_[s].req;
            if (q.cancelled) { done(s,Notice::cancelled); continue; }
            const auto winner=results[m].best;
            q.tokens.push_back(winner);
            events_.push_back({Notice::token,ticket(s),q.made(),winner,m});
            if (std::ranges::find(q.stop,winner)!=q.stop.end()) done(s,Notice::stop);
            else if (q.made()==q.budget) done(s,Notice::length);
        }
        yield_=false;
        lease_={};
    }
};
}  // namespace vegajet::hy41::slots
