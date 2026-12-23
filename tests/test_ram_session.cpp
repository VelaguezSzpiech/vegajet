// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_session.hpp"
#include "core/offload/ram_dispatch.hpp"
#include <cassert>
using namespace vegajet::ram;
struct Fake {
    bool stop=false;
    std::array<int,3> devices() const { return {}; }
    bool drain_requested() const { return stop; }
    bool sdma_upload(unsigned,uintptr_t va,const void* p,size_t n) {
        std::memcpy(reinterpret_cast<void*>(va),p,n); return true;
    }
};
struct Arena {
    explicit Arena(Fake&) {}
    std::vector<uint8_t> mem;
    size_t off=0;
    bool open(size_t n,const std::vector<Slot>&) { mem.resize(n); return true; }
    void* take(size_t n) { if (n>mem.size()-off) return nullptr; off+=n;return mem.data()+off-n; }
    bool close() { mem.clear();return true; }
};
struct Copy {
    Fake& dev;
    Arena& arena;
    bool operator()(Slot dst,const void* src,size_t n) {
        assert(!arena.mem.empty());
        return dev.sdma_upload(dst.rank,uintptr_t(dst.data),src,n);
    }
};
bool room_ok(size_t) { return true; }
int main() {
    using Test=TierSession<Fake,Arena,Copy,room_ok>;
    Fake dev;
    LoadPlan p;
    assert(p.build({9*256},5,{1,0,0,0,0},{768,768,768}));
    alignas(256) unsigned char hot[3][768],scratch[6][1024];
    LoadPlan::Sizes base{uintptr_t(hot[0]),uintptr_t(hot[1]),uintptr_t(hot[2])};
    std::vector<Slot> slots;
    for (unsigned i=0;i<6;i++) slots.push_back({i%3,scratch[i],1024});
    auto read=[](const LoadPlan::Blob& b,void* ptr) {
        std::memset(ptr,3*b.key.expert+b.key.shard+1,b.bytes);
        return b.bytes;
    };
    Test bad(dev),broken(dev),s(dev);
    assert(!bad.start(p,base,slots,3,read) && !bad.get());
    assert(!broken.start(p,base,slots,2,[](auto,void*){return size_t(0);}) && !broken.get());
    assert(s.start(p,base,slots,2,read) && s.healthy());
    Batch batch(*s.get(),3);
    for (unsigned i=0;i<500;i++) {
        uint32_t ids[]={i%5,(i+2)%5};
        assert(batch.submit(0,ids,2)==Result::ok && batch.wait()==Result::ok);
        for (unsigned j=0;j<6;j++) {
            auto& l=batch.data()[j];
            auto ptr=static_cast<const unsigned char*>(l.data);
            assert(ptr[0]==3*ids[j/3]+j%3+1 && ptr[l.bytes-1]==ptr[0]);
        }
        assert(batch.complete()==Result::ok);
    }
    s.get()->guess({0,2,0},0);
    assert(s.close() && !s.get() && !s.healthy());
}
