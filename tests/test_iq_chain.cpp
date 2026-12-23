#include "core/ds41_iq1m_csa.hpp"
#include <cassert>
#include <vector>
using namespace vegajet::ds41_iq1m;
int main() {
    CsaFrame f;
    float freq[32]{},q[1280]{},sink[24]{},out[5120]{};
    std::vector<uint8_t> window(f.ring_bytes),p(8500);
    uint8_t row[288]{};
    f.pos=1048575;f.layer=20;f.window=window.data();f.inv_freq=freq;
    f.visible=f.pos+1;f.selected=512;f.emitted=row;
    for(unsigned j=0;j<512;j++)f.indices[j]=j*2048;
    row[287]=33;freq[31]=.25;q[1279]=9;window.back()=27;
    for(unsigned r=0;r<3;r++) {
        unsigned groups=r==1?2:3;
        f.rank[r]={8*groups,q,sink,out};
        f.weight[r]={1,2,3};
        vjds41spec::MlaLatentArgs a{};
        CsaFrame::Resident live{1ull<<32,2ull<<32};
        CsaFrame::Chain c{};
        assert(f.bytes(r,true)==8496 && f.result(r)==20484);
        assert(f.pack(r,p.data(),p.size(),20480,16,a,&live));
        assert(!std::memcmp(p.data()+f.table,freq,128) && !std::memcmp(p.data()+f.header,q,5120));
        assert(p[f.bytes(r,true)-1]==33 && p[f.bytes(r,true)-289]==27);
        assert(f.bind(r,a,65536,131072,c));
        assert(c.qb.rows==groups*4096 && c.qb.cols==1280 && c.qb.x_f32==20480+f.header);
        assert(c.forward.rows==groups*8 && c.forward.x==c.qb.y_out && c.forward.x==a.qh && c.forward.sign==1);
        assert(c.inverse.x==a.oq && c.inverse.sign==-1 && c.inverse.freq==20480+f.table);
        assert(c.oa.n_groups==groups && c.oa.x_f32==a.oq && c.oa.y_out==a.qh && c.oa.rows==1024);
        assert(c.ob.x_f32==c.oa.y_out && c.ob.cols==groups*1024 && c.ob.rows==5120 && c.ob.y_out==16);
    }
}
