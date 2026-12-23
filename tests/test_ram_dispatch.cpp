// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_dispatch.hpp"
#include "core/offload/ram_links.hpp"
#include <cassert>
using namespace vegajet::ram;
int main() {
    constexpr auto ok=Result::ok;
    int src[60],dst[6];
    Links io(3,6,[](Slot s,const void* p,size_t n){std::memcpy(s.data,p,n);return true;});
    std::vector<Slot> slots;
    for (unsigned j=0;j<6;j++) slots.push_back({j%3,dst+j,4});
    Cache c(io,slots);
    for (unsigned j=0;j<60;j++) {
        src[j]=j;
        assert(c.add({1,j/3,j%3},src+j,4)==ok);
    }
    Lookahead p(2,3);
    Batch batch(c,3);
    uint32_t ids[]={1,2,3};
    assert(batch.submit(1,ids,3)==Result::busy);
    ids[1]=100;
    assert(batch.submit(1,ids,2)==Result::missing);
    ids[1]=2;
    for (int j=0;j<3;j++) assert(p.observe(1,ids,2)==ok);
    uint32_t others[]={4,5};
    assert(batch.submit(1,others,2)==ok && !batch.data());
    assert(p.issue(c,1)==ok && c.stats().guesses==0);
    assert(batch.wait()==ok && batch.complete()==ok);
    assert(p.issue(c,1)==ok && c.stats().guesses==3);
    assert(batch.submit(1,ids,2)==ok && batch.wait()==ok && c.stats().useful==3);
    for (int j=0;j<6;j++) assert(*static_cast<const int*>(batch.data()[j].data)==3+j);
    assert(batch.complete()==ok && p.observe(1,ids,2)==ok);
    assert(batch.submit(1,others,2)==ok && batch.complete()==ok);
    assert(p.issue(c,1)==ok && c.stats().guesses==6);
    auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
    while (!c.idle(0) || !c.idle(1) || !c.idle(2)) {
        assert(c.poll_guesses()==ok && std::chrono::steady_clock::now()<deadline);
        std::this_thread::yield();
    }
    assert(p.observe(1,others,2)==ok && p.issue(c,1)==ok && c.stats().guesses==6);
    assert(batch.submit(1,others,2)==ok && batch.wait()==ok);
    for (int j=0;j<6;j++) assert(*static_cast<const int*>(batch.data()[j].data)==12+j);
    assert(batch.complete()==ok);
}
