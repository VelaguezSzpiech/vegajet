// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_dfly_store.hpp"
#include <cassert>
#include <cstdio>
using namespace vegajet;
using namespace ram::dfly;
struct Fake {
    struct Arena {
        size_t base=0,size=0,uploaded=0;
        size_t alloc(size_t n,size_t align) { assert(!size && align==4096); size=n; return base; }
    } arena[3]{{1ull<<35},{2ull<<35},{3ull<<35}};
    unsigned writes=0,fail=0;
    int devices_[3]{};
    Arena& vram_arena(unsigned r) { return arena[r]; }
    std::array<int,3> devices() const { return {}; }
    bool drain_requested() const { return false; }
    bool sdma_upload(unsigned r,size_t dst,const void* p,size_t n) {
        auto& a=arena[r];
        assert(dst>=a.base && dst+n<=a.base+a.size && p && n);
        a.uploaded+=n;
        return ++writes!=fail;
    }
};
int main(int argc,char** argv) {
    SafetensorsSet st;
    Store invalid;
    assert(!invalid.plan(st,true));
    assert(argc>=2 && st.open(argv[1]));
    Store::Sizes dense{355679752,359857672,287718920};
    for (bool fp:{true,false}) {
        Store s;
        assert(s.plan(st,fp) && s.fp4()==fp);
        auto n=s.bytes(),expected=dense;
        for (unsigned r=0;r<3;r++) {
            for (auto& i:inter) expected[r]+=128*stride(i[r],fp);
            assert(n[r]>=expected[r] && n[r]-expected[r]<65536 && !(n[r]%4096));
            std::printf("DERIVED %s aligned rank=%u bytes=%zu\n",fp?"fp4":"q2",r,n[r]);
        }
        Fake dev;
        auto small=n; --small[2];
        assert(!s.load(st,dev,small) && !dev.arena[0].size);
        if (argc>2 && std::string(argv[2])==(fp?"fp4":"q2")) {
            assert(s.load(st,dev,n));
            std::array<Jobs,3> jobs;
            std::array<Store::Frame,3> frames;
            for (auto& f:frames) f={16,32,48,64,80,96,112};
            for (unsigned l=0;l<3;l++) {
                assert(s.bind(l,frames,jobs));
                for (unsigned r=0;r<3;r++) {
                    assert(dev.arena[r].uploaded==expected[r]);
                    assert(jobs[r].gu.experts==s.va(r,std::to_string(l)+(fp?".E.fp4":".E.q2")));
                    assert(jobs[r].valid(inter[l][r]));
                }
            }
            std::printf("MEASURED full stream PASS writes=%u\n",dev.writes);
        } else {
            dev.fail=2;
            assert(!s.load(st,dev,n) && dev.writes==2 && !s.va(0,"freq") && !s.bytes()[1]);
        }
    }
}
