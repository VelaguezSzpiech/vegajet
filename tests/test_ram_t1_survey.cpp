// SPDX-License-Identifier: AGPL-3.0-only
#include "tools/ram_t1_survey.hpp"
#include <cassert>
using namespace vegajet::ds41_iq1m;
int main(int argc,char** argv) {
    assert(argc==2);
    T1Survey data;
    assert(data.open(argv[1]));
    std::vector<float> x;
    for (auto& d:data.domain) {
        assert(!d.gather(14,d.ids[0],0,x));
        assert(!d.gather(1,d.ids[0]+1,0,x));
        for (size_t t=0;t<d.ids.size();t++) for (unsigned j=0;j<2;j++) {
            assert(d.gather(j?14:1,d.ids[t],t,x));
            assert(x.size()==6144 && std::equal(x.begin(),x.end(),d.rows.begin()+(j*d.ids.size()+t)*6144));
        }
        assert(!d.gather(1,0,d.ids.size(),x));
    }
    assert(!data.text.open(std::filesystem::path(argv[1])/"fit-code.in"));
}
