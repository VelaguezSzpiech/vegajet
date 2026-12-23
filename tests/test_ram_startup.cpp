// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_kfd.hpp"
#include <cassert>
using namespace vegajet::ram;
struct Fake {
    size_t calls=0, fail=3;
    bool stop=false;
    std::vector<int> devices() const { return {0,1,2}; }
    bool drain_requested() const { return stop; }
    bool sdma_warmup_word(size_t r,uint64_t dst,uint64_t src) {
        assert(r==calls && dst==4*(r+1) && src==64);
        ++calls;
        return r!=fail;
    }
};
int main() {
    static_assert(vegajet::kfd::kSdmaTimeoutUs==5000000);
    using namespace startup;
    assert(!admissible(0,true) && admissible(32ull<<30,false));
    assert(!admissible((32ull<<30)+1,false) && admissible(34ull<<30,true));
    assert(!admissible((34ull<<30)+1,true));
    Fake dev;
    std::vector<Slot> slots{{1,(void*)8,4},{0,(void*)4,4},{1,(void*)16,4}};
    assert(!warmup(dev,64,slots) && !dev.calls);
    slots.push_back({2,(void*)12,4});
    assert(warmup(dev,64,slots) && dev.calls==3);
    dev.calls=0; dev.fail=1;
    assert(!warmup(dev,64,slots) && dev.calls==2);
    dev.stop=true;
    assert(!warmup(dev,64,slots) && dev.calls==2);
}
