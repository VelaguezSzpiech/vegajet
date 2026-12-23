// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_routes.hpp"
#include <cassert>
#include <cstdio>
using namespace vegajet::ram;
int main() {
    Routes r(2,3);
    uint32_t ids[] = {0,2,0};
    assert(r.record_to("test.routes"));
    assert(!r.row(0,0,ids,3) && !r.row(0,2,ids,1));
    assert(r.row(1,1,ids,2) && r.save("test.counts"));
    std::ifstream f("test.counts");
    for (unsigned i=0;i<6;i++) {
        unsigned l,e,n;
        assert(f>>l>>e>>n);
        assert(l==i/3 && e==i%3 && n==(i==3 || i==5));
    }
    std::ofstream("test.placement") << "0 0 42 1\n0 1 42 0\n";
    std::vector<uint8_t> v;
    assert(load_placement("test.placement",{42},2,42,v) && v[0] && !v[1]);
    assert(!load_placement("test.placement",{42},2,41,v));
    assert(!load_placement("test.placement",{41},2,42,v));
    std::ofstream("test.placement",std::ios::app) << "x";
    assert(!load_placement("test.placement",{42},2,42,v) && v[0]);
    for (auto file : {"test.placement","test.routes","test.counts"}) std::remove(file);
}
