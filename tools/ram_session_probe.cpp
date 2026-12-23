// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_eviction.hpp"
// Coordinator only under rig guard. Synthetic TP3 weights, no shader launches.
#include "core/offload/ram_session.hpp"
#include "core/offload/ram_dispatch.hpp"
#include <cstdio>
using namespace vegajet;
using namespace vegajet::ram;
static uint32_t first(Key k) { return (k.expert*3+k.shard+1)*0x9e3779b9u; }
static bool run(kfd::Device& dev) {
    LoadPlan plan;
    std::vector<uint8_t> hot(33);
    hot.back()=1;
    if (!plan.build({7649280},33,hot,{4<<20,4<<20,4<<20})) return false;
    std::vector<Slot> slots;
    LoadPlan::Sizes base{};
    for (unsigned r=0;r<3;r++) {
        base[r]=dev.vram_arena(r).alloc(plan.resident[r]);
        for (unsigned i=0;i<6;i++) {
            auto va=dev.vram_arena(r).alloc(plan.slot[r]);
            slots.push_back({r,reinterpret_cast<void*>(va),plan.slot[r]});
        }
    }
    Session s(dev);
    auto read=[](const LoadPlan::Blob& b,void* p) {
        for (size_t j=0;j<b.bytes/4;j++) static_cast<uint32_t*>(p)[j]=first(b.key)+j;
        return b.bytes;
    };
    if (!s.start(plan,base,slots,6,read)) return false;
    Batch batch(*s.get(),3);
    using namespace std::chrono;
    double elapsed=0;
    for (unsigned it=0;it<128;it++) {
        uint32_t ids[6];
        for (unsigned j=0;j<6;j++) ids[j]=(it*6+j)%32;
        if (it%8==0) ids[5]=32;
        auto start=steady_clock::now();
        if (!s.healthy() || batch.submit(0,ids,6)!=Result::ok) return false;
        bool ok=batch.wait()==Result::ok;
        elapsed+=duration<double>(steady_clock::now()-start).count();
        // Exclusive readback: no pending jobs/guesses. Check both ends of
        // each slot after repeated asynchronous eviction, including hot.
        for (unsigned j=0;j<18 && ok && it%7==0;j++) {
            auto l=batch.data()[j];
            uint32_t x=0,y=0;
            auto want=first({0,ids[j/3],j%3});
            ok=l.rank==j%3 && dev.sdma_download(l.rank,&x,uintptr_t(l.data),4) &&
               dev.sdma_download(l.rank,&y,uintptr_t(l.data)+l.bytes-4,4) &&
               x==want && y==want+l.bytes/4-1;
        }
        if (batch.complete()!=Result::ok || !ok) return false;
    }
    auto stats=s.get()->stats();
    std::fprintf(stderr,"MEASURED session all links %.3f GB/s incl submit+wait, bytes=%llu wait_ns=%llu\n",
                 double(stats.bytes)/elapsed/1e9,(unsigned long long)stats.bytes,(unsigned long long)stats.wait_ns);
    return stats.hits==16*3 && stats.bytes==uint64_t(128*6-16)*7649280 && s.close();
}
int main() {
    auto before=kfd::Device::release_refusal_count();
    kfd::Device dev;
    std::string err;
    bool ok=dev.prepare_compute(0.125,16,&err) && dev.devices().size()==3 && run(dev);
    ok=vegajet::ram::check_eviction() && ok;
    dev.shutdown();
    ok=ok && dev.teardown_verified(before);
    std::fprintf(stderr,"session probe %s %s\n",ok ? "PASS" : "FAIL",err.c_str());
    return !ok;
}
