// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_links.hpp"
#include <cassert>
using namespace vegajet::ram;
int main() {
    int src[20], dst[3]{};
    std::atomic<int> entered{0};
    Links io(3,3,[&](Slot slot,const void* p,size_t n){
        ++entered;
        auto deadline = std::chrono::steady_clock::now()+std::chrono::seconds(2);
        while (entered<3 && std::chrono::steady_clock::now()<deadline) std::this_thread::yield();
        if (entered<3) return false;
        std::memcpy(slot.data,p,n);
        return true;
    });
    Cache cache(io,{{0,dst,4},{1,dst+1,4},{2,dst+2,4}},{2,1,2});
    for (unsigned i=0;i<20;i++) {
        src[i] = i+42;
        assert(cache.add({0,i},src+i,4)==Result::ok);
    }
    Lease l[3];
    for (unsigned i=0;i<1000;i++) {
        for (unsigned j=0;j<3;j++) {
            unsigned id = (i*3+j)%20;
            if (j==0) cache.guess({0,id});
            assert(cache.fetch({0,id},l[j])==Result::ok);
        }
        assert(l[0].rank==0 && l[1].rank==2 && l[2].rank==1);
        for (int j=2;j>=0;j--) {
            assert(cache.wait(l[j])==Result::ok);
            assert(*static_cast<const int*>(l[j].data)==src[(i*3+j)%20]);
            assert(cache.release(l[j])==Result::ok);
        }
    }
    assert(cache.stats().useful==1000 && cache.stats().copies==3000);
    cache.guess({0,0},0);
    assert(cache.fetch({0,1},l[0],0)==Result::ok && cache.wait(l[0])==Result::ok);
    assert(dst[0]==src[1] && cache.release(l[0])==Result::ok);
    Links broken(1,1,[](Slot,const void*,size_t){ return false; });
    Cache c(broken,{{0,dst,4}});
    assert(c.add({0,0},src,4)==Result::ok);
    assert(c.fetch({0,0},l[0])==Result::ok && c.fetch({0,0},l[1])==Result::ok);
    for (int j : {0,1}) {
        assert(c.wait(l[j])==Result::failed);
        assert(c.release(l[j])==Result::ok);
    }
    assert(!broken.healthy() && c.fetch({0,0},l[2])==Result::failed);
}
