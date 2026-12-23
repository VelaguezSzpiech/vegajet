// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_kv_tail.hpp"
#include <cassert>
using namespace vegajet::ram;
struct Deferred : Copies {
    struct Job { void* dst; const void* src; size_t bytes; };
    std::vector<Job> jobs;
    size_t finishes=0;
    bool start(size_t i,Slot s,const void* p,size_t n) override {
        assert(!jobs.at(i).dst);
        jobs[i]={s.data,p,n}; return true;
    }
    bool finish(size_t i) override {
        auto& j=jobs.at(i);
        assert(j.dst);
        ++finishes;
        std::memcpy(j.dst,j.src,j.bytes); j={}; return true;
    }
};
int main() {
    constexpr auto ok=Result::ok;
    constexpr unsigned end=1<<20, count=192;
    for (unsigned stride:{288,68}) for (unsigned ratio:{1,2}) {
        std::vector<unsigned char> plane(end/ratio*stride);
        uint32_t src[count+2], normal=0;
        std::vector<Slot> slots{{0,&normal,4}};
        KvTail tail({0,plane.data(),plane.size()},stride,ratio,8192);
        for (unsigned j=0;j<count;j++) assert(tail.append(slots,512)==ok);
        Deferred io;
        io.jobs.resize(slots.size());
        Cache cache(io,slots);
        Lease l;
        for (unsigned i=0;i<count+2;i++) {
            src[i]=i+100;
            assert(cache.add({0,i},src+i,4)==ok);
            if (i<=count) {
                assert(cache.fetch({0,i},l,0)==ok && cache.wait(l)==ok && l.data==slots[i].data);
                assert(cache.release(l)==ok);
            }
        }
        cache.guess({0,count+1},0);
        assert(io.jobs[0].dst==&normal && cache.rolling_count()==count);
        for (unsigned i=count;i>0;i--) {
            auto safe=slots[i].safe_tokens;
            assert(cache.reserve_context(safe)==ok);
            assert(cache.fetch({0,i},l,0)==ok && cache.reserve_context(safe+1)==Result::busy);
            assert(cache.wait(l)==ok && l.data==slots[i].data && !std::memcmp(l.data,src+i,4));
            assert(cache.release(l)==ok);
            auto before=io.finishes;
            assert(cache.reserve_context(safe+1)==ok && cache.rolling_count()==i-1);
            assert(before==io.finishes && cache.missing_bytes({0,i},0)==4);
            std::memset(plane.data()+safe/ratio*stride,0x55,stride);
        }
        assert(cache.reserve_context(end)==ok);
        std::memset(plane.data(),0x77,plane.size());
        assert(cache.fetch({0,count+1},l)==ok && cache.wait(l)==ok && normal==src[count+1]);
        assert(cache.release(l)==ok);
        for (unsigned i=0;i<count;i++) {
            assert(cache.fetch({0,i},l)==ok && cache.wait(l)==ok && l.data==&normal && normal==src[i]);
            assert(cache.release(l)==ok);
        }
        for (auto v:plane) assert(v==0x77);
    }
}
