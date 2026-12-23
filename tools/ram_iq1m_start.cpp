// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_eviction.hpp"
// Coordinator-only guarded startup probe. No shader launches. Admission and
// expected samples are prepared before opening KFD. No disk reads on replay.
#include "core/offload/ram_engine.hpp"
#include "core/offload/ram_dispatch.hpp"
#include <cstring>
using namespace vegajet;
using namespace ds41_iq1m;
namespace {
constexpr size_t reserve=900000000;
struct Sample {
    unsigned layer,id;
    struct Shard { size_t bytes; uint32_t first,last; } shard[3];
};
bool prepare(const char* path,const char* placement,std::vector<Sample>& checks,size_t& slab,std::string& err) {
    GgufShardSet g;
    RamImage image;
    if (!verified_open(g,path,err) || !image.build(g,placement,{reserve,reserve,reserve})) return false;
    slab=*std::max_element(image.slab.begin(),image.slab.end());
    std::vector<uint8_t> buf;
    for (unsigned l=0;l<40;l++) for (unsigned hot:{0,1}) {
        unsigned e=0;
        while (e<384 && image.permanent[l*384+e]!=hot) ++e;
        if (e==384) continue;
        Sample sample{l,e,{}};
        for (unsigned r=0;r<3;r++) {
            size_t n=image.layout[(384*l+e)*3+r].total_bytes;
            buf.resize(n);
            ExpertBlobLayout x;
            if (!g.stream_expert_blob(l,e,r,hot,buf.data(),n,&x,&err) || x.total_bytes!=n) return false;
            auto& dst=sample.shard[r];
            dst.bytes=n;
            std::memcpy(&dst.first,buf.data(),4);
            std::memcpy(&dst.last,buf.data()+n-4,4);
        }
        checks.push_back(sample);
    }
    return !checks.empty() && ram::host_room(image.plan.registered_bytes+image.cpu);
}
bool check(kfd::Device& dev,RamEngine& engine,const std::vector<Sample>& samples) {
    for (size_t end:{1,1048576}) {
        if (!engine.reserve_context(end)) return false;
        for (auto& sample:samples) {
            if (dev.drain_requested() || !engine.get()) return false;
            ram::Batch b(*engine.get(),3);
            if (b.submit(sample.layer,&sample.id,1)!=ram::Result::ok) return false;
            bool ok=b.wait()==ram::Result::ok;
            for (unsigned r=0;r<3 && ok;r++) {
                auto& lease=b.data()[r];
                auto want=sample.shard[r];
                uint32_t a=0,z=0;
                ok=lease.rank==r && lease.bytes==want.bytes &&
                    dev.sdma_download(r,&a,uintptr_t(lease.data),4) &&
                    dev.sdma_download(r,&z,uintptr_t(lease.data)+lease.bytes-4,4) && a==want.first && z==want.last;
                if (!ok) std::fprintf(stderr,"sample mismatch layer=%u expert=%u rank=%u\n",sample.layer,sample.id,r);
            }
            if (b.complete()!=ram::Result::ok || !ok) return false;
        }
        if (!engine.get() || !ram::host_room(0)) return false;
        auto s=engine.get()->stats();
        std::fprintf(stderr,"MEASURED replay high_water=%zu cumulative requests=%llu bytes=%llu wait_ns=%llu\n",
                     end,(unsigned long long)s.requests,(unsigned long long)s.bytes,(unsigned long long)s.wait_ns);
    }
    return true;
}
}
int main(int argc,char** argv) {
    if (argc!=4 || std::strcmp(argv[1],"--iq1m-ram")) {
        std::fprintf(stderr,"usage: ram_iq1m_start --iq1m-ram SHARD1 PLACEMENT\n"); return 2;
    }
    size_t slab=0;
    std::string err;
    std::vector<Sample> samples;
    if (!prepare(argv[2],argv[3],samples,slab,err)) {
        std::fprintf(stderr,"refused before KFD: %s\n",err.c_str()); return 1;
    }
    using namespace std::chrono;
    auto before=kfd::Device::release_refusal_count();
    kfd::Device dev;
    // Allocate just the largest slab, rounded to the KFD arena BO alignment.
    bool ok=dev.prepare_compute(double(align_up(slab,2<<20))/(1ull<<30),16,&err);
    if (ok) {
        RamEngine engine(dev);
        auto start=steady_clock::now();
        ok=engine.start(argv[2],argv[3],{reserve,reserve,reserve},err);
        std::fprintf(stderr,"MEASURED start_s=%.3f %s\n",duration<double>(steady_clock::now()-start).count(),ok?"ok":"failed");
        if (ok) ok=check(dev,engine,samples);
        ok=engine.close() && ok;
    }
    ok=vegajet::ram::check_eviction() && ok;
    dev.shutdown();
    ok=dev.teardown_verified(before) && ok;
    std::fprintf(stderr,"RAM IQ1M %s %s\n",ok?"PASS":"FAIL",err.c_str());
    return !ok;
}
