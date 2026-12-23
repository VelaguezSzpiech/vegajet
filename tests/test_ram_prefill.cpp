// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_prefill.hpp"
#include <cassert>
#include <cstdio>
#include <fstream>
using namespace vegajet;
using namespace vegajet::ds41_iq1m;

struct Fixture {
    RamImage image;
    std::vector<uint32_t> data;
    ram::Blocking io;
    uint32_t slots[3][36];
    ram::Cache cache;
    unsigned drains=0;
    std::vector<ram::Slot> storage() {
        std::vector<ram::Slot> s;
        for (unsigned r=0;r<3;r++) for (auto& v:slots[r]) s.push_back({r,&v,sizeof(v)});
        return s;
    }
    explicit Fixture(const char* path=nullptr):data(46080),cache(io,storage()) {
        image.permanent.resize(15360);
        image.layout.resize(data.size());
        if (path) {
            std::ifstream f(path);
            unsigned l,e,b,h;
            for (unsigned i=0;i<15360;i++) {
                assert(f>>l>>e>>b>>h);
                assert(l==i/384 && e==i%384 && h<2);
                image.permanent[i]=h;
            }
        }
        for (unsigned i=0;i<data.size();i++) {
            unsigned r=i%3, id=i/3;
            auto& x=image.layout[i];
            x.total_bytes=4; x.inter_len=256*(2+r); x.gate_type=x.up_type=19; x.down_type=22;
            data[i]=i;
            assert(cache.add({id/384,id%384,r},&data[i],4,image.permanent[id]?r:ram::any_rank)==ram::Result::ok);
        }
    }
    bool run(unsigned l,const RoutedRow* rows,unsigned n,bool fail=false,bool quiesce=true) {
        std::vector<const PrefillStripe*> readers;
        unsigned seen[64]{};
        auto submit=[&](const PrefillStripe& p) {
            assert(p.row<n && p.count && p.count<=6 && p.gu_type==19 && p.down_type==22);
            readers.push_back(&p);
            return !fail;
        };
        auto drain=[&] {
            ++drains;
            for (auto* ptr:readers) {
                const auto& p=*ptr;
                const auto& row=rows[p.row];
                unsigned phase=!image.permanent[l*384+*reinterpret_cast<const unsigned*>(p.slots[0][0].gate_ptr)/3%384];
                assert(p.add==bool(seen[p.row]));
                unsigned k=0;
                for (unsigned j=0;j<6;j++) {
                    unsigned id=l*384+row.ids[j];
                    if (image.permanent[id]==phase) continue;
                    assert(k<p.count);
                    for (unsigned r=0;r<3;r++) {
                        auto& v=p.slots[r][k];
                        assert(v.weight==row.weights[j] && v.inter==256*(2+r));
                        assert(*reinterpret_cast<const uint32_t*>(v.down_ptr)==3*id+r);
                    }
                    ++k;
                }
                assert(k==p.count);
                seen[p.row]+=k;
                assert(p.last==(seen[p.row]==6));
            }
            readers.clear();
            return quiesce;
        };
        if (!prefill_routes(cache,image,l,rows,n,submit,drain)) return false;
        for (unsigned i=0;i<n;i++) assert(seen[i]==6);
        return true;
    }
};
int main(int argc,char** argv) {
    RoutedRow rows[64]{};
    for (unsigned i=0;i<64;i++) for (unsigned j=0;j<6;j++) {
        rows[i].ids[j]=6*i+j; rows[i].weights[j]=float(6*i+j);
    }
    {
        Fixture f;
        assert(f.run(39,rows,64) && f.drains==11 && f.cache.stats().copies==384*3);
        for (auto& r:rows) r=rows[0];
        assert(f.run(39,rows,64) && f.cache.stats().copies==390*3);
        assert(!f.run(39,rows,64,true) && f.cache.reserve_context(1)==ram::Result::ok);
        rows[63].ids[5]=0;
        auto requests=f.cache.stats().requests;
        assert(!f.run(39,rows,64) && requests==f.cache.stats().requests);
        assert(!f.run(39,rows,1,false,false) && f.cache.reserve_context(2)==ram::Result::busy);
    }
    if (argc==3) {
        std::ifstream trace(argv[2]);
        std::vector<RoutedRow> sample(2400*40);
        for (unsigned i=8;i<6416;i++) for (unsigned l=0;l<40;l++) {
            unsigned t,layer;
            assert(trace>>t>>layer && t==i && layer==l);
            RoutedRow row{};
            for (unsigned j=0;j<6;j++) {assert(trace>>row.ids[j]); row.weights[j]=float(j+1);}
            if (i>=4016) sample[l*2400+i-4016]=row;
        }
        for (unsigned d=0;d<2;d++) {
            Fixture f(argv[1]);
            for (unsigned start=0;start<1200;start+=64) for (unsigned l=0;l<40;l++)
                assert(f.run(l,&sample[l*2400+d*1200+start],std::min(64u,1200-start)));
            auto stats=f.cache.stats();
            assert(f.drains==19*40 && stats.copies==3*(d?6292u:3442u));
            std::printf("MEASURED host replay domain=%u batches=%u copies=%llu\n",d,f.drains,
                        static_cast<unsigned long long>(stats.copies/3));
        }
    }
}
