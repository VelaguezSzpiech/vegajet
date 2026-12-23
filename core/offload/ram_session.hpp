// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_kfd.hpp"
#include "ram_load.hpp"
#include <memory>

namespace vegajet::ram {
// Single request dispatcher; exclusive SDMA queues. Device, slot buffers and
// contiguous per-rank hot ranges outlive the session and all GPU readers.
template<class Device,class Arena,class Copy,bool (*room)(size_t)=host_room>
class TierSession {
    Device& dev;
    Arena arena;
    std::unique_ptr<Links> links;
    std::unique_ptr<Cache> cache;
    bool attempted=false, live=false;
  public:
    explicit TierSession(Device& device):dev(device),arena(device) {}
    TierSession(const TierSession&)=delete;
    // Read callback: size_t(const LoadPlan::Blob&, void* destination).
    // All reads occur before publication. On failure discard the session;
    // no in-process retry on a poisoned queue.
    template<class Read>
    bool start(const LoadPlan& plan,const LoadPlan::Sizes& hot_base,
               const std::vector<Slot>& slots,size_t ordinary_per_rank,Read read) {
        if (attempted || dev.devices().size()!=3 || dev.drain_requested() || !ordinary_per_rank) return false;
        attempted=true;
        LoadPlan::Sizes ordinary{};
        for (auto s:slots) {
            if (s.rank>=3 || !s.data || (uintptr_t(s.data)&3) || s.bytes<4) return false;
            if (s.safe_tokens==SIZE_MAX && s.bytes>=plan.slot[s.rank]) ++ordinary[s.rank];
        }
        if (*std::min_element(ordinary.begin(),ordinary.end())<ordinary_per_rank ||
            !arena.open(plan.registered_bytes,slots)) return false;
        links=std::make_unique<Links>(3,slots.size(),Copy{dev,arena});
        cache=std::make_unique<Cache>(*links,slots);
        // Workers have no jobs until the complete Tier is published. Only
        // this loader thread uses the pre-warmed SDMA upload queues here.
        auto source=[&](const LoadPlan::Blob& b,void* dst)->size_t {
            if (dev.drain_requested()) return 0;
            if (b.key.expert==0 && b.key.shard==0 && !room(0)) return 0;
            return read(b,dst);
        };
        auto upload=[&](unsigned rank,uintptr_t va,const void* p,size_t n) {
            return !dev.drain_requested() && dev.sdma_upload(rank,va,p,n);
        };
        live=plan.stream(*cache,arena,hot_base,source,upload) && !dev.drain_requested() && room(0);
        return live;
    }
    Cache* get() const { return live ? cache.get() : nullptr; }
    bool healthy() const { return live && links->healthy() && !dev.drain_requested(); }
    // Call only at a drained GPU boundary. Destruction order also forces
    // pending guesses to complete before arena unregistration on failure.
    bool close() {
        live=false;
        cache.reset();
        bool ok=!links || links->healthy();
        links.reset();
        return arena.close() && ok;
    }
};
using Session=TierSession<kfd::Device,Registered,Sdma>;
} // namespace vegajet::ram
