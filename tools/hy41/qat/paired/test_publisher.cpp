// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only address/packing/publication proof. Never initialize devices or a lease.
#include "tools/hy41_q07.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>

using namespace vegajet::hy41;
using namespace vegajet::hy41::q07;
struct Buffers { uint64_t cur=0, sparse[kLayers]{}; };

template<class F> void reject(F run) {
    bool rejected=false;
    try { run(); } catch (const std::runtime_error&) { rejected=true; }
    assert(rejected);
}

int main(int argc,char** argv) {
    assert(argc==8);
    Descriptor tmp(::open(argv[1],directory_flags));
    tmp.private_dir();
    const std::string lease(32,'0');
    assert(job_id(lease) && !job_id(lease+"/") && !job_id("/../") && !job_id(std::string(32,'A')));
    for (unsigned j=2;j<8;++j) {
        std::ifstream in(argv[j]);
        unsigned budget,t;
        std::string name;
        assert(in>>name>>budget);
        std::vector<uint32_t> ids;
        while (in>>t) ids.push_back(t);
        assert(in.eof() && approved(name,ids,budget));
        Capture c;
        reject([&]{ c.begin(name,ids,budget,false); });
        assert(!approved(name,ids,budget-1));
        assert(!approved("q07-heldout-packaging-parse",ids,budget));
        for (auto& i:ids) { ++i; assert(!approved(name,ids,budget)); --i; }
    }
    Capture c;
    c.prompt=10; c.budget=16; c.active=true;
    std::vector<float> dump(20*kDim);
    std::array<float,kDim> head;
    std::vector<uint16_t> caches(kLayers*24*kKvRow);
    Buffers b{};
    b.cur=uintptr_t(head.data());
    for (unsigned l:layers) {
        b.sparse[l]=uintptr_t(caches.data()+24*kKvRow*l);
        for (unsigned p=0;p<24;++p) for (unsigned d=0;d<kKvRow;++d)
            caches[24*kKvRow*l+sparse_at(p,d)]=uint16_t(1000+l*600+p*17+d);
    }
    auto down=[](unsigned r,void* to,uint64_t src,size_t len) {
        assert(!r); std::memcpy(to,reinterpret_cast<void*>(src),len); return true;
    };
    unsigned p=0;
    for (unsigned k:{4u,3u,2u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u}) {
        c.pass(p,k,p>=c.prompt);
        for (unsigned l=0;l<kLayers;++l) {
            c.tap(l,"site attn",0,[](auto,auto){std::abort();});
            c.tap(l,"q_a+kv_a+index_k",1,[](auto,auto){std::abort();});
            c.tap(l,"q_a+kv_a+index_k",0,[&](unsigned m,size_t off){
                assert(off%stride==0 && off/4+kDim<=dump.size());
                std::fill_n(dump.data()+off/4,kDim,float(100*(p+m)+l));
            });
        }
        for (unsigned m=0;m<k;++m) {
            head.fill(float(100*(p+m)+42));
            c.commit(p+m,m,100+p+m,b,uintptr_t(dump.data()),down);
        }
        p+=k;
    }
    assert(c.rows.size()==24);
    for (unsigned n=0;n<p;++n) {
        const auto& row=c.rows[n];
        assert(row.pos==n && row.token==100+n);
        for (unsigned j=0;j<6;++j) {
            for (float v:row.dense[j]) assert(v==100*n+(j==5?42:layers[j]));
            if (j<5) for (unsigned d=0;d<kKvRow;++d)
                assert(row.kv[j][d]==1000+layers[j]*600+n*17+d);
        }
    }
    const uint32_t header[]={0x37305148,1,c.prompt,15,124,c.budget};
    reject([&]{ publish(tmp.fd,"../",header,c.rows); });
    assert(::symlinkat("bad-place",tmp.fd,experiment)==0);
    reject([&]{ publish(tmp.fd,lease,header,c.rows); });
    assert(::unlinkat(tmp.fd,experiment,0)==0);
    const auto sha=publish(tmp.fd,lease,header,c.rows);
    reject([&]{ publish(tmp.fd,lease,header,c.rows); });
    std::string name=std::string(argv[1])+"/"+experiment+"/"+lease+"/rows.hq07";
    struct stat s{};
    assert(!::lstat(name.c_str(),&s) && S_ISREG(s.st_mode) && (s.st_mode&07777)==0400 &&
           s.st_nlink==1 && size_t(s.st_size)==sizeof header+24*sizeof(Frame));
    std::cout<<"SYNTHETIC_TEST_ONLY approved=6 rejected=all_single_token_mutations "
             <<"widths=4,3,2,1 frames="<<c.rows.size()<<" sha256="<<sha<<"\n";
}
