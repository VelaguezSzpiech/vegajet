// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_iq.hpp"
#include <cassert>
using namespace vegajet;
using namespace ds41_iq1m;
using namespace ram;
struct Fake:Tier {
    unsigned live=0,cold_wait=0,calls=0;
    bool active=false,fail=false;
    Result add(Key,const void*,size_t,uint32_t) override { return Result::failed; }
    Result fetch(Key k,Lease& a,uint32_t r) override {
        assert(!calls && k.layer==39 && r==k.shard);
        ++live; a={reinterpret_cast<void*>(uintptr_t((k.expert+1)*4096+r*1024)),768,r,k.expert};
        return Result::ok;
    }
    Result wait(const Lease& a) override {
        if (a.ticket%2) { ++cold_wait; if (fail) return Result::failed; }
        return Result::ok;
    }
    Result release(const Lease&) override { assert(!active && live); --live; return Result::ok; }
    void guess(Key,uint32_t) override {}
    Stats stats() const override { return {}; }
};
int main() {
    RamImage a;
    a.permanent.resize(15360); a.layout.resize(46080);
    for (unsigned i=0;i<384;i++) {
        a.permanent[39*384+i]=!(i%2);
        for (unsigned r=0;r<3;r++) {
            auto& x=a.layout[(39*384+i)*3+r];
            x.total_bytes=768; x.up_off=256; x.down_off=512; x.inter_len=256*(1+r);
            x.gate_type=x.up_type=19; x.down_type=22;
        }
    }
    RoutedRow rows[6]{};
    Routes routes(40,384);
    for (unsigned m=1;m<=6;m++) for (bool split:{false,true}) for (unsigned step:{0,1,6}) {
        Fake f;
        for (unsigned i=0;i<m;i++) for (unsigned j=0;j<6;j++) {
            rows[i].ids[j]=step*i+j; rows[i].weights[j]=float(i*6+j);
        }
        unsigned seen[3][36]{};
        auto submit=[&](const IqPhase& p) {
            assert(p.rows==m && p.gu_type==19 && p.down_type==22 && f.live==3*(6+(m-1)*step));
            assert(p.last==(!split || f.calls==1) && p.add==(m==1 && f.calls==1));
            assert(bool(f.cold_wait)==p.last);
            f.active=true; ++f.calls;
            for (unsigned r=0;r<3;r++) for (unsigned j=0;j<p.count;j++) {
                auto& d=p.rank[r];
                auto check=[&](const auto& v,float weight) {
                    unsigned pos=unsigned(weight);
                    assert(pos<m*6 && ++seen[r][pos]==1);
                    auto id=rows[pos/6].ids[pos%6];
                    assert(v.inter==256*(1+r) && v.gate_ptr==(id+1)*4096+r*1024);
                    assert(v.up_ptr==v.gate_ptr+256 && v.down_ptr==v.gate_ptr+512);
                };
                if (m==1) check(d.slots[j],d.slots[j].weight);
                else for (unsigned k=0;k<d.gu[j].m_rows;k++) {
                    auto& g=d.gu[j]; auto& b=d.down[j];
                    check(b,b.weight[k]);
                    assert(g.act_row[k]==g.out_row[k]/6 && b.act_row[k]==g.out_row[k]);
                    assert(b.out_row[k]==b.act_row[k] && b.weight[k]==float(b.out_row[k]));
                }
            }
            return true;
        };
        auto drain=[&]{assert(f.active); f.active=false; return true;};
        assert(routed(f,a,39,rows,m,submit,drain,split,&routes,m));
        assert(!f.live && !f.active && f.calls==1+unsigned(split));
        for (auto& rank:seen) for (unsigned i=0;i<m*6;i++) assert(rank[i]==1);
    }
    Fake f;
    auto submit=[&](const IqPhase&){f.active=true; return f.fail;};
    auto drain=[&]{assert(f.active); f.active=false; return true;};
    for (bool fail:{false,true}) {
        f.fail=fail; assert(!routed(f,a,39,rows,6,submit,drain)); assert(!f.live && !f.active);
    }
    rows[0].ids[0]=1; assert(!routed(f,a,39,rows,6,submit,drain));
}
