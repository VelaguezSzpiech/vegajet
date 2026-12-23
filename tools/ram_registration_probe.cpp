// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_eviction.hpp"
// Coordinator only, under rig guard. No shader launches. Exercise every BO.
#include "core/offload/ram_kfd.hpp"
#include <cstdio>
using namespace vegajet;
using namespace vegajet::ram;
static bool run(kfd::Device& dev, unsigned gib) {
    constexpr size_t block = 4<<20;
    std::vector<Slot> slots;
    for (unsigned r=0;r<3;r++) {
        auto va = dev.vram_arena(r).alloc(block);
        if (!va) return false;
        slots.push_back({r,reinterpret_cast<void*>(va),block});
    }
    Registered arena(dev);
    if (!arena.open(size_t(gib)<<30,slots)) return false;
    std::vector<char*> chunks;
    for (unsigned i=0;i<gib;i++) {
        char* p = static_cast<char*>(arena.take(1ull<<30));
        if (!p) return false;
        chunks.push_back(p);
    }
    std::vector<char> check(block);
    for (unsigned i=0;i<gib;i++) {
        if (!host_room(0) || dev.drain_requested()) return false;
        // Exclusive queue ownership: join workers before blocking readback.
        {
            Links io(3,3,Sdma{dev,arena});
            Cache tier(io,slots);
            Lease leases[3];
            for (unsigned r=0;r<3;r++) {
                auto* p = chunks[i]+r*block;
                auto* words = reinterpret_cast<uint32_t*>(p);
                for (unsigned j=0;j<block/4;j++) words[j]=(i*3+r)*0x9e3779b9u+j;
                if (tier.add({i,r},p,block)!=Result::ok ||
                    tier.fetch({i,r},leases[r],r)!=Result::ok) return false;
            }
            for (auto l : leases)
                if (tier.wait(l)!=Result::ok || tier.release(l)!=Result::ok) return false;
        }
        for (auto s : slots)
            if (!dev.sdma_download(s.rank,check.data(),uintptr_t(s.data),block) ||
                std::memcmp(check.data(),chunks[i]+s.rank*block,block)) return false;
        std::fprintf(stderr,"MEASURED registered %u GiB checked chunk %u\n",gib,i);
    }
    return host_room(0) && arena.close();
}
int main(int argc,char** argv) {
    if (argc!=2 || (std::strcmp(argv[1],"1") && std::strcmp(argv[1],"32") && std::strcmp(argv[1],"34"))) return 2;
    auto before = kfd::Device::release_refusal_count();
    kfd::Device dev;
    std::string err;
    bool ok = dev.prepare_compute(0.125,16,&err) && dev.devices().size()==3 && run(dev,std::atoi(argv[1]));
    ok=vegajet::ram::check_eviction() && ok;
    dev.shutdown();
    ok = ok && dev.teardown_verified(before);
    std::fprintf(stderr,"registration probe %s %s\n",ok?"PASS":"FAIL",err.c_str());
    return !ok;
}
