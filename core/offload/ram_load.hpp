// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_cache.hpp"
#include <algorithm>
#include <array>

namespace vegajet::ram {
// No alternate weight image or expert index on disk. Enumerate once for
// admission, then stream in the same order into final destinations.
struct LoadPlan {
    using Sizes=std::array<size_t,3>;
    struct Blob { Key key; size_t bytes; bool hot; };
    std::vector<Blob> blobs;
    Sizes resident{}, slot{};
    size_t payload=0, registered_bytes=0;

    // IQ1_M target: every gate/up row and down block has the same 1/9
    // granularity. No plane padding for these tensors. Compare actual bytes
    // returned by the loader before registering any key.
    bool build(const std::vector<size_t>& layer_bytes,uint32_t experts,
               const std::vector<uint8_t>& hot,const Sizes& hot_budget) {
        constexpr size_t chunk=1ull<<30, max_ram=34ull<<30;
        if (!experts || layer_bytes.empty() || layer_bytes.size()>UINT32_MAX ||
            hot.size()!=layer_bytes.size()*experts) return false;
        LoadPlan next;
        size_t used=0;
        for (uint32_t l=0;l<layer_bytes.size();l++) {
            size_t bytes=layer_bytes[l];
            if (!bytes || bytes>chunk || bytes%(9*256)) return false;
            for (uint32_t e=0;e<experts;e++) {
                auto permanent=hot[size_t(l)*experts+e];
                if (permanent>1) return false;
                for (uint32_t r=0;r<3;r++) {
                    unsigned blocks=permanent ? 3 : r==1 ? 2 : 3+((r==0)==(e%2==0));
                    size_t n=bytes/9*blocks;
                    if (permanent) {
                        if (n>hot_budget[r]-next.resident[r]) return false;
                        next.resident[r]+=n;
                    } else {
                        next.slot[r]=std::max(next.slot[r],n);
                        next.payload+=n;
                        if (n>chunk-used) { next.registered_bytes+=chunk-used; used=0; }
                        next.registered_bytes+=n;
                        if (next.registered_bytes>max_ram) return false;
                        used+=n;
                    }
                    next.blobs.push_back({{l,e,r},n,permanent!=0});
                }
            }
        }
        next.registered_bytes=(next.registered_bytes+4095)&~size_t(4095);
        *this=std::move(next);
        return true;
    }

    // host.take(n) is Registered::take. Hot storage is allocated contiguously
    // once per rank (not per expert). read(blob,dst) returns actual byte count
    // or 0 on failure; upload(rank,device_va,src,n) must finish before return.
    // Any failure invalidates the entire startup, never serve a partial Tier.
    template<class Arena,class Read,class Upload>
    bool stream(Tier& tier,Arena& host,const Sizes& base,Read read,Upload upload) const {
        if (blobs.empty()) return false;
        for (size_t r=0;r<3;r++) if (resident[r] &&
            (!base[r] || (base[r]&255) || resident[r]>UINTPTR_MAX-base[r])) return false;
        Sizes cursor=base;
        std::vector<uint8_t> staging;
        for (const Blob& b:blobs) {
            auto rank=b.key.shard;
            void* ptr;
            if (b.hot) {
                if (staging.size()<b.bytes) staging.resize(b.bytes);
                ptr=staging.data();
            } else ptr=host.take(b.bytes);
            if (!ptr || read(b,ptr)!=b.bytes) return false;
            if (b.hot) {
                if (!upload(rank,cursor[rank],ptr,b.bytes)) return false;
                ptr=reinterpret_cast<void*>(cursor[rank]);
                cursor[rank]+=b.bytes;
            }
            if (tier.add(b.key,ptr,b.bytes,b.hot ? rank : any_rank)!=Result::ok) return false;
        }
        return true;
    }
};
} // namespace vegajet::ram
