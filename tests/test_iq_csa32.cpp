#include "core/ds41_iq1m_csa.hpp"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa_common.hpp"
#include <cassert>
#include <vector>
#include <random>
#include <cstdio>
using namespace vegajet::ds41_iq1m;
// CPU emulation of four online waves versus scalar two-pass attention on original ring + picks.
int main() {
    std::mt19937 gen(49);
    std::vector<uint8_t> ring(128*528), cmp(1025*288), packet(CsaFrame::capacity);
    float x[512],q[512],out[512],sink=0;
    auto fill=[&](float* p){for(int i=0;i<512;i++) p[i]=int(gen()%2001-1000)/512.f;};
    for (unsigned j=0;j<128;j++){fill(x);vj_csa::window_encode_row(x,ring.data()+528*j,512);}
    for (unsigned j=0;j<1025;j++){fill(x);vj_csa::fp4_e4m3_pack_row(x,cmp.data()+288*j,512);}
    for (unsigned pos:{0,1,7,126,127,128,129,511,512,513,1024,1048575}) for(int type=0;type<3;type++) {
        fill(q); sink=type==0?95.f:-1.f;
        CsaFrame f; f.pos=pos; f.window=ring.data(); f.rank[0]={1,q,&sink,out};
        f.selected=type?std::min(512u,(pos+1)/type):0;
        for (unsigned j=0;j<f.selected;++j) f.rows[j]=cmp.data()+288*(2*j+1);
        vjds41spec::MlaLatentArgs a{};
        assert(!f.pack(0,packet.data(),f.bytes(0)-1,1,1,a));
        assert(f.pack(0,packet.data(),packet.size(),uintptr_t(packet.data()),uintptr_t(out),a));
        assert(!std::memcmp(q,(void*)a.qh,2048));
        const unsigned n=std::min(pos+1,128u);
        double ref[512]{},den=std::exp(double(sink));
        float m[4]={-1e30f,-1e30f,-1e30f,-1e30f},l[4]{},acc[4][512]{};
        for (unsigned t=128-n;t<128+f.selected;++t) {
            unsigned w=t%4,slot=(pos+1+t)%128;
            const uint8_t* src=t<128?ring.data()+528*slot:f.rows[t-128];
            uint32_t id=0;
            if(t>=128) std::memcpy(&id,(void*)(a.sel+4*(t-128)),4);
            auto row=(const uint8_t*)(t<128?a.win+slot*a.win_stride:a.cmp+id*a.cmp_stride);
            assert(!std::memcmp(src,row,t<128?528:288));
            float dot[64]{}; double exact=0;
            for(unsigned d=0;d<512;d++) {
                x[d]=t<128?vj_csa::decode_window_elem(src,d,512):vj_csa::decode_cmp_elem(src,d,512);
                exact+=double(q[d])*x[d]; dot[d/8]+=q[d]*x[d];
            }
            for(int step:{16,8,4,2,1,32}) for(int i=0;i<64;i++) if(!(i&step)) dot[i]+=dot[i+step];
            double p=std::exp(exact/std::sqrt(512.)); den+=p;
            float score=dot[0]*a.softmax_scale,mx=std::max(score,m[w]);
            float alpha=std::exp(m[w]-mx),beta=std::exp(score-mx);
            l[w]=l[w]*alpha+beta; m[w]=mx;
            for(unsigned d=0;d<512;d++){ref[d]+=p*x[d];acc[w][d]=acc[w][d]*alpha+x[d]*beta;}
        }
        float mx=std::max(sink,*std::max_element(m,m+4)),sum=std::exp(sink-mx);
        for(unsigned w=0;w<4;w++)sum+=l[w]*std::exp(m[w]-mx);
        double e=0,b=0;
        for(unsigned d=0;d<512;d++) {
            float v=0;for(unsigned w=0;w<4;w++)v+=acc[w][d]*std::exp(m[w]-mx);
            double y=ref[d]/den; b+=y*y;e+=std::pow(y-v/sum,2);
        }
        assert(std::sqrt(e/std::max(b,1e-40))<1e-5);
    }
    puts("PASS 36 CPU CSA frames");
}
