// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_load.hpp"
#include <cassert>
#include <cstdio>
using namespace vegajet::ram;
struct Host {
    unsigned char space[9*256*2];
    size_t cursor=0;
    void* take(size_t n) {
        if (n>sizeof(space)-cursor) return nullptr;
        cursor+=n;
        return space+cursor-n;
    }
};
int main() {
    LoadPlan plan;
    assert(!plan.build({1},1,{0},{}));
    assert(!plan.build({9*256},1,{1},{768,767,768}));
    assert(plan.build({9*256},3,{0,0,1},{768,768,768}));
    assert(plan.payload==4608 && plan.registered_bytes==8192);
    assert((plan.slot==LoadPlan::Sizes{1024,512,1024}));
    assert(plan.blobs[0].bytes==1024 && plan.blobs[3].bytes==768);
    alignas(256) unsigned char hot[3][768];
    unsigned char slots[3][1024];
    Host host;
    Blocking io;
    Cache c(io,{{0,slots[0],1024},{1,slots[1],512},{2,slots[2],1024}});
    LoadPlan::Sizes base{uintptr_t(hot[0]),uintptr_t(hot[1]),uintptr_t(hot[2])};
    auto read=[](auto b,void* p){std::memset(p,b.key.expert*3+b.key.shard+1,b.bytes);return b.bytes;};
    auto upload=[](unsigned,uintptr_t va,const void* p,size_t n){std::memcpy(reinterpret_cast<void*>(va),p,n);return true;};
    assert(plan.stream(c,host,base,read,upload));
    for (auto b:plan.blobs) {
        Lease l;
        assert(c.fetch(b.key,l,b.key.shard)==Result::ok && c.wait(l)==Result::ok);
        assert(l.bytes==b.bytes && l.data==(b.hot ? hot[b.key.shard] : slots[b.key.shard]));
        for (size_t j=0;j<l.bytes;j++) assert(static_cast<const unsigned char*>(l.data)[j]==b.key.expert*3+b.key.shard+1);
        assert(c.release(l)==Result::ok);
    }
    assert(!plan.stream(c,host,base,read,upload));
    // Real allocation payloads, synthetic hot set. Independently simulate
    // Registered::take including every chunk boundary, without allocating GBs.
    std::vector<size_t> sizes={6912000,6912000,6912000,6912000,6912000,7188480,7649280,7649280,8386560,7649280,
        7649280,8386560,7649280,7649280,6912000,6912000,7649280,6912000,7649280,6912000,
        8386560,6912000,6912000,7188480,8017920,9123840,7649280,7649280,7649280,7649280,
        7649280,6912000,7188480,6912000,6912000,6912000,6912000,7188480,8202240,9861120};
    std::vector<uint8_t> flags(40*384);
    LoadPlan::Sizes budgets{27ull<<30,27ull<<30,27ull<<30};
    assert(!plan.build(sizes,384,flags,budgets));
    for (unsigned i=0;i<flags.size();i++) flags[i]=(i%384)<263;
    assert(plan.build(sizes,384,flags,budgets));
    size_t end=0;
    constexpr size_t chunk=1ull<<30;
    for (auto b:plan.blobs) if (!b.hot) {
        if (end%chunk+b.bytes>chunk) end=(end/chunk+1)*chunk;
        end+=b.bytes;
    }
    assert(plan.registered_bytes==(end+4095)/4096*4096 && plan.payload+3*plan.resident[0]==114874122240ull);
    std::printf("DERIVED registered %zu cold %zu hot/rank %zu\n",plan.registered_bytes,plan.payload,plan.resident[0]);
}
