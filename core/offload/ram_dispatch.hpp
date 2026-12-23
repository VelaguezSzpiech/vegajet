// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_cache.hpp"
#include <algorithm>

namespace vegajet::ram {
// Submit in router order, once per unique expert (including verifier unions).
// Do independent work before wait(). No implicit GPU reader synchronization.
class Batch {
    Tier& tier;
    std::vector<Lease> leases;
    uint32_t ranks;
    bool waited = false;
    Result status = Result::ok;
  public:
    explicit Batch(Tier& t, uint32_t tp) : tier(t), ranks(tp) {}
    Batch(const Batch&) = delete;
    Result submit(uint32_t layer, const uint32_t* ids, size_t count) {
        return submit(layer,ids,count,nullptr);
    }
    // Optional per-shard demand miss bytes, in lease order. Guesses have
    // separate counters; a hit on an unfinished guess can still incur wait.
    Result submit(uint32_t layer, const uint32_t* ids, size_t count, size_t* miss_bytes) {
        if (!leases.empty() || !ranks || !ids || !count || count > leases.max_size()/ranks)
            return Result::invalid;
        waited=false;
        leases.reserve(count*ranks);
        for (size_t j=0;j<count;j++) for (uint32_t r=0;r<ranks;r++) {
            Lease l;
            auto before=miss_bytes ? tier.stats().bytes : 0;
            auto rc=tier.fetch({layer,ids[j],r},l,r);
            if (miss_bytes) miss_bytes[j*ranks+r]=tier.stats().bytes-before;
            if (rc!=Result::ok) {
                // No GPU reader can exist yet. Drain even partial TP groups.
                return complete()==Result::ok ? rc : Result::failed;
            }
            leases.push_back(l);
        }
        return Result::ok;
    }
    Result wait() {
        if (!waited) for (auto& l:leases) if (tier.wait(l)!=Result::ok) status=Result::failed;
        waited=true;
        return status;
    }
    uint32_t tp() const { return ranks; }
    const Lease* data() const { return waited && status==Result::ok && !leases.empty() ? leases.data() : nullptr; }
    // Mandatory after ALL consumers complete, even on failure.
    Result complete() {
        auto rc=wait();
        for (auto& l:leases) if (tier.release(l)!=Result::ok) rc=Result::failed;
        leases.clear(); waited=false; status=Result::ok;
        return rc;
    }
};

// Optional raw-decode lookahead. Observe once per layer per token. Call issue
// for the NEXT layer immediately after waiting for this layer's demand.
// Reset on sequence changes. Never changes the list of evaluated experts.
class Lookahead {
    struct Item { uint32_t id; unsigned streak; };
    struct History {
        std::vector<Item> items;
        uint32_t pending = any_rank;
        unsigned tries = 0, correct = 0, cooldown = 0;
    };
    std::vector<History> history;
    uint32_t ranks;
  public:
    Lookahead(size_t layers,uint32_t tp) : history(layers), ranks(tp) {}
    void reset() { for (auto& h:history) h=History{}; }
    Result observe(uint32_t layer,const uint32_t* ids,size_t n) {
        if (layer>=history.size() || !ids || !n) return Result::invalid;
        auto& h=history[layer];
        if (h.cooldown) --h.cooldown;
        if (h.pending!=any_rank) {
            ++h.tries;
            h.correct += std::find(ids,ids+n,h.pending)!=ids+n;
            h.pending=any_rank;
            if (h.tries>=4 && h.correct*4<h.tries*3) {
                h.cooldown=32;
                h.correct=h.tries=0;
            } else if (h.tries==16) { h.correct/=2; h.tries/=2; }
        }
        for (auto& x:h.items) x.streak=std::find(ids,ids+n,x.id)==ids+n ? 0 : std::min(x.streak+1,255u);
        h.items.erase(std::remove_if(h.items.begin(),h.items.end(),[](auto x){return !x.streak;}),h.items.end());
        for (size_t j=0;j<n;j++) {
            if (std::none_of(h.items.begin(),h.items.end(),[&](auto x){return x.id==ids[j];}))
                h.items.push_back({ids[j],1});
        }
        return Result::ok;
    }
    Result issue(Cache& c,uint32_t layer) {
        if (layer>=history.size() || !ranks) return Result::invalid;
        auto rc=c.poll_guesses();
        if (rc!=Result::ok) return rc;
        auto& h=history[layer];
        if (h.cooldown || h.pending!=any_rank) return Result::ok;
        for (uint32_t r=0;r<ranks;r++) if (!c.idle(r)) return Result::ok;
        Item best{any_rank,2};
        for (auto x:h.items) if (x.streak>best.streak) {
            for (uint32_t r=0;r<ranks;r++) if (c.missing_bytes({layer,x.id,r},r)) { best=x; break; }
        }
        if (best.id!=any_rank) {
            auto before=c.stats().guesses;
            for (uint32_t r=0;r<ranks;r++) c.guess({layer,best.id,r},r);
            if (c.stats().guesses!=before) h.pending=best.id;
        }
        return Result::ok;
    }
};
} // namespace vegajet::ram
