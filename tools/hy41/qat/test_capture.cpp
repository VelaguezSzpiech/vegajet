// SPDX-License-Identifier: AGPL-3.0-only
// Literal synthetic data for offline tests only. No target, runtime or weights.
#include "capture.hpp"
#include <cassert>
#include <iostream>
using namespace vegajet::hy41;
using namespace vegajet::hy41::q07;
struct Buffers { uint64_t cur; uint64_t sparse[kLayers]; };
template<class F> void reject(F fn) {
    try {fn();} catch (const std::runtime_error&) {return;}
    std::abort();
}
int main(int argc,char** argv) {
    assert(argc==3);
    const std::string dir=argv[1], name=argv[2];
    const std::vector<uint32_t> ids{3,5,7,9,name.starts_with("q07-train-")?11u:13u}, made{100,101,102,103,104,105,106,107,108,109,110,111};
    unsetenv("HY41_Q07_PRIVATE_DIR");
    Capture c; c.begin(name,ids,12,false); assert(!c.active);
    setenv("HY41_Q07_PRIVATE_DIR",dir.c_str(),1);
    reject([&]{ c.begin(name,ids,12,false); });
    reject([&]{ c.begin(name,{3,5,7,9,12},12,true); });
    c.begin(name,ids,12,true);
    reject([&]{ c.pass(1,1,false); });
    reject([&]{ c.pass(5,2,true); });
    std::vector<float> dump(20*kDim);
    std::array<float,kDim> head;
    std::vector<uint16_t> caches(kLayers*16*kKvRow);
    Buffers b{}; b.cur=uintptr_t(head.data());
    for (unsigned l:layers) {
        b.sparse[l]=uintptr_t(caches.data()+l*16*kKvRow);
        for (unsigned p=0;p<16;++p) for (unsigned d=0;d<kKvRow;++d)
            caches[l*16*kKvRow+sparse_at(p,d)]=uint16_t(1000+l*600+p*17+d);
    }
    auto down=[](unsigned r,void* to,uint64_t src,size_t len) {
        assert(!r); std::memcpy(to,reinterpret_cast<void*>(src),len); return true;
    };
    for (unsigned p=0;p<16;) {
        unsigned k=p?1:4;
        c.pass(p,k,p>=5);
        for (unsigned l=0;l<42;++l) {
            c.tap(l,"site attn",0,[](auto,auto){std::abort();});
            c.tap(l,"q_a+kv_a+index_k",0,[&](unsigned m,size_t off){
                assert(off%stride==0 && off/4+kDim<=dump.size());
                std::fill_n(dump.data()+off/4,kDim,float(100*(p+m)+l));
            });
        }
        for (unsigned m=0;m<k;++m) {
            head.fill(float(100*(p+m)+42));
            c.commit(p+m,m,p+m<5?ids[p+m]:made[p+m-5],b,uintptr_t(dump.data()),down);
        }
        p+=k;
    }
    reject([&]{c.finish(ids,made,false);});
    auto wrong=made; wrong[2]++;
    reject([&]{c.finish(ids,wrong,true);});
    c.finish(ids,made,true);
    std::cout<<"SYNTHETIC_TEST_ONLY "<<name<<" OFF, request gate, commit, cancellation, short tail OK\n";
}
