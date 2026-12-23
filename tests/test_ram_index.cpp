// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_cache.hpp"
#include <cassert>
#include <random>
using namespace vegajet::ram;
struct Fault : Copies {
    bool fail_start = false, fail_end = false;
    bool start(size_t, Slot s, const void* p, size_t n) override {
        if (fail_start) return false;
        std::memcpy(s.data,p,n);
        return true;
    }
    bool finish(size_t) override { return !fail_end; }
};
int main() {
    Fault io;
    uint64_t src[4096], dst[1152];
    std::vector<Slot> slots;
    for (unsigned i=0;i<1152;i++) slots.push_back({i%3,dst+i,8});
    Cache cache(io,slots);
    for (unsigned i=0;i<4096;i++) {
        src[i] = i;
        assert(cache.add({0,i},src+i,8)==Result::ok);
    }
    std::mt19937 rng(31);
    std::vector<std::pair<Lease,uint64_t>> held;
    for (unsigned i=0;i<100000 || !held.empty();i++) {
        if (i<100000 && (held.empty() || (held.size()<1070 && rng()%2))) {
            unsigned id=rng()%4096, r=rng()%4;
            if (r==3) r=any_rank;
            if (rng()%2) cache.guess({0,unsigned(rng()%4096)},r);
            Lease l;
            auto rc=cache.fetch({0,id},l,r);
            if (rc==Result::busy) continue;
            assert(rc==Result::ok && (r==any_rank || l.rank==r));
            held.emplace_back(l,id);
        } else {
            auto& item=held[rng()%held.size()];
            auto [l,id]=item;
            assert(cache.wait(l)==Result::ok && *static_cast<const uint64_t*>(l.data)==id);
            assert(cache.release(l)==Result::ok && cache.wait(l)==Result::invalid);
            item=held.back(); held.pop_back();
        }
    }
    Cache c(io,{{0,dst,4},{0,dst+1,8}});
    assert(c.add({1,1},src,8)==Result::ok && c.add({1,2},src+1,8)==Result::ok);
    Lease l;
    c.guess({1,1}); io.fail_end=true;
    assert(c.fetch({1,2},l)==Result::failed);
    io.fail_end=false; io.fail_start=true;
    assert(c.fetch({1,1},l)==Result::failed);
    io.fail_start=false;
    assert(c.fetch({1,2},l)==Result::ok && c.wait(l)==Result::ok && dst[1]==1 && c.release(l)==Result::ok);
}
