// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_kv_tail.hpp"
#include <cassert>
using namespace vegajet::ram;
constexpr auto ok=Result::ok;
void check(size_t stride,size_t ratio) {
    constexpr size_t end=1<<20, prefix=8192, bytes=2519040;
    std::vector<unsigned char> plane(end/ratio*stride), slot(bytes), source(bytes,0x3c);
    Blocking io;
    Cache cache(io,{{0,slot.data(),bytes}});
    KvTail tail({0,plane.data(),plane.size()},stride,ratio,prefix);
    std::vector<size_t> limits;
    size_t written=0;
    auto reserve=[&](size_t tokens) {
        assert(cache.reserve_context(tokens)==ok);
        size_t used=(tokens+ratio-1)/ratio*stride;
        assert(used>=written && used<=plane.size());
        std::memset(plane.data()+written,0xad,used-written);
        written=used;
    };
    reserve(prefix);
    for (unsigned j=0;;j++) {
        Key k{0,j};
        assert(cache.add(k,source.data(),bytes)==ok);
        if (!j) assert(tail.preload(cache,k,bytes,[](Slot,const void*,size_t){return false;})==Result::failed);
        auto rc=tail.preload(cache,k,bytes,[&](Slot dst,const void* p,size_t n){
            size_t offset=static_cast<unsigned char*>(dst.data)-plane.data();
            assert(offset>=written && offset+bytes<=plane.size() && uintptr_t(dst.data)%256==0);
            limits.push_back(offset/stride*ratio);
            std::memcpy(dst.data,p,n);
            return true;
        });
        if (rc==Result::busy) break;
        assert(rc==ok && cache.missing_bytes(k,0)==0);
    }
    assert(!limits.empty() && limits.size()==cache.loan_count());
    for (unsigned j=limits.size();j--;) {
        Key k{0,j}; Lease l;
        reserve(limits[j]);
        assert(cache.fetch(k,l,0)==ok && cache.wait(l)==ok && l.data!=slot.data());
        assert(std::memcmp(l.data,source.data(),bytes)==0);
        assert(cache.reserve_context(limits[j]+1)==Result::busy && cache.release(l)==ok);
        auto calls=cache.stats().copies;
        reserve(limits[j]+1);
        assert(cache.loan_count()==j && cache.stats().copies==calls && cache.missing_bytes(k,0)==bytes);
        assert(cache.fetch(k,l,0)==ok && cache.wait(l)==ok && l.data==slot.data());
        assert(std::memcmp(l.data,source.data(),bytes)==0 && cache.release(l)==ok);
    }
    reserve(end);
    assert(!cache.loan_count() && cache.reserve_context(1)==ok);
    for (auto v:plane) assert(v==0xad);
}
int main() {
    for (size_t stride:{288,68}) for (size_t ratio:{1,2}) check(stride,ratio);
}
