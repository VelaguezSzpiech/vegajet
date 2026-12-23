// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_tier.hpp"
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <unordered_map>
#include <vector>

namespace vegajet::ram {
struct Slot {
    uint32_t rank;
    void* data;
    size_t bytes;
    size_t safe_tokens = SIZE_MAX; // finite: revocable KV tail, demand only
};
// Transfer implementation and non-overlapping slot buffers outlive Cache.
struct Copies {
    virtual ~Copies() = default;
    virtual bool start(size_t index, Slot dst, const void* src, size_t bytes) = 0;
    virtual bool ready(size_t) { return false; } // optional nonblocking poll
    virtual bool finish(size_t index) = 0; // terminal even on error
};
struct Blocking final : Copies {
    bool start(size_t, Slot dst, const void* src, size_t bytes) override {
        std::memcpy(dst.data, src, bytes);
        return true;
    }
    bool ready(size_t) override { return true; }
    bool finish(size_t) override { return true; }
};
class Cache final : public Tier {
    struct Hash {
        size_t operator()(Key k) const { return (k.layer * 65537u + k.expert) * 31u + k.shard; }
    };
    struct Source { const void* data; size_t bytes; uint32_t rank; };
    struct Entry {
        Slot slot;
        Key key{};
        uint64_t age = 0;
        size_t refs = 0;
        bool pending = false, speculative = false;
        Entry *prev = nullptr, *next = nullptr;
    };
    struct Queue { Entry *head = nullptr, *tail = nullptr; };
    struct Bank {
        std::unordered_map<Key,Entry*,Hash> index;
        std::map<size_t,Queue> free, rolling;
        Entry* victim(size_t bytes,bool speculative) {
            auto it=free.lower_bound(bytes);
            Entry* best=it==free.end() ? nullptr : it->second.head;
            if (!speculative) {
                auto alt=rolling.lower_bound(bytes);
                if (alt!=rolling.end() && (!best || alt->second.head->age < best->age))
                    best=alt->second.head;
            }
            return best ? best : guess;
        }
        Entry* guess = nullptr;
        size_t queued = 0;
        void put(Entry& e) {
            auto& q = (e.slot.safe_tokens==SIZE_MAX ? free : rolling)[e.slot.bytes];
            e.prev = q.tail;
            e.next = nullptr;
            if (q.tail) q.tail->next = &e;
            else q.head = &e;
            q.tail = &e;
        }
        void take(Entry& e) {
            if (guess == &e) { guess = nullptr; return; }
            auto& pool = e.slot.safe_tokens==SIZE_MAX ? free : rolling;
            auto it = pool.find(e.slot.bytes);
            auto& q = it->second;
            if (e.prev) e.prev->next = e.next;
            else q.head = e.next;
            if (e.next) e.next->prev = e.prev;
            else q.tail = e.prev;
            if (!q.head) pool.erase(it);
        }
    };
    std::map<uint32_t,Bank> banks;
    struct Handle { Lease lease; Entry* entry; bool waited; };
    Copies& io;
    std::unordered_map<Key, Source, Hash> sources;
    std::unordered_map<uint64_t, Handle> handles;
    std::unordered_map<Key, Source, Hash> loans;
    std::multimap<size_t, Key> expiry;
    std::multimap<size_t, Entry*> rolling_expiry;
    size_t high_water = 0;
    std::vector<Entry> entries;
    Stats counters;
    std::vector<double> rates;
    // Uniform capacity per rank on TP3. Mixed sizes use best fit.
    bool guessing = false;
    double cost(const Entry& e, size_t bytes) const {
        auto r = e.slot.rank;
        double load = banks.at(r).queued;
        return (load + bytes) / (r < rates.size() && rates[r] > 0 ? rates[r] : 1.0);
    }
    uint64_t clock = 0;
    inline static std::atomic<uint64_t> next{1};
    bool finish(Entry& e) {
        if (e.pending) {
            e.pending = false;
            auto& bank = banks.at(e.slot.rank);
            bank.queued -= sources.at(e.key).bytes;
            using namespace std::chrono;
            auto t = steady_clock::now();
            if (!io.finish(&e - entries.data())) {
                bank.index.erase(e.key);
                e.age = 0;
            }
            counters.wait_ns += duration_cast<nanoseconds>(steady_clock::now()-t).count();
        }
        return e.age != 0;
    }
    Handle* find(const Lease& l) {
        auto it = handles.find(l.ticket);
        if (it == handles.end()) return nullptr;
        const Lease& a = it->second.lease;
        return a.data == l.data && a.bytes == l.bytes && a.rank == l.rank ? &it->second : nullptr;
    }
  public:
    Cache(Copies& copies, const std::vector<Slot>& slots, std::vector<double> bandwidth = {})
        : io(copies), rates(std::move(bandwidth)) {
        for (auto s : slots) entries.push_back({s});
        for (auto& e : entries) if (e.slot.data && e.slot.rank != any_rank) {
            banks[e.slot.rank].put(e);
            if (e.slot.safe_tokens!=SIZE_MAX) rolling_expiry.emplace(e.slot.safe_tokens,&e);
        }
    }
    Cache(const Cache&) = delete;
    ~Cache() override { for (auto& e : entries) finish(e); }
    Result add(Key k, const void* p, size_t n, uint32_t rank = any_rank) override {
        return p && n && sources.emplace(k, Source{p,n,rank}).second ? Result::ok : Result::invalid;
    }
    // Cold-load only. Caller owns exclusive unused KV tails, never DMA
    // targets of Copies. The callback completes the copy before publication.
    template<class Copy>
    Result lend(Key k, Slot dst, size_t safe_tokens, Copy copy) {
        auto it = sources.find(k);
        if (it == sources.end()) return Result::missing;
        auto s = it->second;
        if (!handles.empty() || !dst.data || dst.rank == any_rank || dst.bytes < s.bytes ||
            s.rank != any_rank || safe_tokens < high_water || loans.count(k)) return Result::invalid;
        if (!copy(dst,s.data,s.bytes)) return Result::failed;
        loans.emplace(k, Source{dst.data,s.bytes,dst.rank});
        expiry.emplace(safe_tokens,k);
        return Result::ok;
    }
    // Before the step, at a drained reader boundary. Includes speculative
    // positions, padded writes and restores. No copy, fence or wait here.
    Result reserve_context(size_t end) {
        if (!handles.empty()) return Result::busy;
        if (end <= high_water) return Result::ok;
        high_water = end;
        // Rolling slots cannot be guess targets. With no leases all their
        // demand fences have finished, even when other slots are guessing.
        while (!rolling_expiry.empty() && rolling_expiry.begin()->first < end) {
            Entry& e=*rolling_expiry.begin()->second;
            auto& bank=banks.at(e.slot.rank);
            bank.take(e);
            if (e.age) bank.index.erase(e.key);
            e.age=0;
            rolling_expiry.erase(rolling_expiry.begin());
        }
        while (!expiry.empty() && expiry.begin()->first < end) {
            loans.erase(expiry.begin()->second);
            expiry.erase(expiry.begin());
        }
        return Result::ok;
    }
    size_t loan_count() const { return loans.size(); }
    size_t rolling_count() const { return rolling_expiry.size(); }
    Result fetch(Key k, Lease& out, uint32_t rank = any_rank) override {
        auto it = sources.find(k);
        if (it == sources.end()) return Result::missing;
        Source s = it->second;
        if (!loans.empty()) {
            auto loan = loans.find(k);
            if (loan != loans.end() && (rank == any_rank || rank == loan->second.rank)) s = loan->second;
        }
        Entry* chosen = nullptr;
        if (s.rank != any_rank) {
            if (rank != any_rank && rank != s.rank) return Result::invalid;
            if (guessing) return Result::ok;
            ++counters.hits;
        } else {
            Entry* victim = nullptr;
            for (auto& [r,bank] : banks) {
                if (rank != any_rank && r != rank) continue;
                auto hit = bank.index.find(k);
                if (hit != bank.index.end()) { chosen = hit->second; break; }
                if (guessing && bank.queued) continue;
                Entry* e = bank.victim(s.bytes,guessing);
                if (!e || e->slot.bytes < s.bytes) continue;
                if (!victim || (e->pending != victim->pending ? !e->pending :
                    cost(*e,s.bytes) < cost(*victim,s.bytes) ||
                    (cost(*e,s.bytes) == cost(*victim,s.bytes) && e->age < victim->age))) victim = e;
            }
            if (chosen) {
                if (guessing) return Result::ok;
                ++counters.hits;
                if (!chosen->refs) banks.at(chosen->slot.rank).take(*chosen);
                if (chosen->speculative) ++counters.useful;
            }
            else {
                if (!victim) return Result::busy;
                chosen = victim;
                // A wrong guess can still be writing. Never repurpose before its fence.
                auto& bank = banks.at(chosen->slot.rank);
                bank.take(*chosen);
                if (chosen->pending && !finish(*chosen)) { bank.put(*chosen); return Result::failed; }
                if (chosen->age) { ++counters.evictions; bank.index.erase(chosen->key); }
                chosen->age = 0;
                if (!io.start(chosen - entries.data(), chosen->slot, s.data, s.bytes)) {
                    bank.put(*chosen);
                    return Result::failed;
                }
                chosen->pending = true;
                bank.queued += s.bytes;
                chosen->key = k;
                bank.index.emplace(k,chosen);
                if (guessing) bank.guess = chosen;
                ++counters.copies;
                counters.bytes += s.bytes;
            }
            chosen->speculative = guessing;
            chosen->age = ++clock;
            if (guessing) { ++counters.guesses; return Result::ok; }
            ++chosen->refs;
            s.rank = chosen->slot.rank;
            s.data = chosen->slot.data;
        }
        ++counters.requests;
        out = {s.data,s.bytes,s.rank,next++};
        handles.emplace(out.ticket, Handle{out,chosen,false});
        return Result::ok;
    }
    Result wait(const Lease& l) override {
        auto* h = find(l);
        if (!h) return Result::invalid;
        h->waited = true;
        if (!h->entry) return Result::ok;
        return finish(*h->entry) ? Result::ok : Result::failed;
    }
    Result release(const Lease& l) override {
        auto* h = find(l);
        if (!h || !h->waited) return Result::invalid;
        if (h->entry && !--h->entry->refs) banks.at(h->entry->slot.rank).put(*h->entry);
        handles.erase(l.ticket);
        return Result::ok;
    }
    // A previous wrong guess must not disable later guesses forever. Poll
    // only at a scheduling boundary, never wait on demand's critical path.
    Result poll_guesses() {
        for (auto& [r,b] : banks) {
            Entry* e = b.guess;
            if (!e || !io.ready(e-entries.data())) continue;
            b.take(*e);
            bool ok = finish(*e);
            b.put(*e);
            if (!ok) return Result::failed;
        }
        return Result::ok;
    }
    size_t missing_bytes(Key k, uint32_t rank) const {
        auto it = sources.find(k);
        auto bank = banks.find(rank);
        auto loan = loans.find(k);
        if (loan != loans.end() && loan->second.rank == rank) return 0;
        if (it == sources.end() || it->second.rank != any_rank || bank == banks.end() ||
            bank->second.index.count(k)) return 0;
        return it->second.bytes;
    }
    bool idle(uint32_t rank) const {
        auto b = banks.find(rank);
        return b != banks.end() && !b->second.queued;
    }
    void guess(Key k, uint32_t rank = any_rank) override {
        Lease unused;
        guessing = true;
        fetch(k, unused, rank);
        guessing = false;
    }
    Stats stats() const override { return counters; }
};
} // namespace vegajet::ram
