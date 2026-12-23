// SPDX-License-Identifier: AGPL-3.0-only
// Link with ggml-quants.c (-ffunction-sections -Wl,--gc-sections).
#include "core/offload/ram_dfly_image.hpp"
#include "ops/kernels/vj_dfly2_tiles.hpp"
#include <cassert>
#include <cstdio>
extern "C" void dequantize_row_mxfp4(const void*,float*,int64_t);
using namespace vegajet;
using namespace ram::dfly;
namespace {
float as_float(uint32_t bits) { float x; std::memcpy(&x,&bits,4); return x; }
uint32_t word(const void* p) { uint32_t v; std::memcpy(&v,p,4); return v; }
// Reorder low-first E2M1 into ggml low half / high half, without using
// the new tile permutation. Independently decode all 64 source values.
void reference(const uint8_t* src,const uint8_t* scales,float* out) {
    uint8_t block[34];
    for (unsigned h=0;h<2;h++) {
        block[17*h]=scales[h];
        for (unsigned i=0;i<16;i++) {
            auto nib=[&](unsigned j){return (src[h*16+j/2]>>((j%2)*4))&15;};
            block[17*h+1+i]=uint8_t(nib(i)+16*nib(i+16));
        }
    }
    dequantize_row_mxfp4(block,out,64);
}
struct Check:ImageSink {
    SafetensorsSet st;
    bool fp=false;
    size_t checked=0;
    bool put(unsigned r,const std::string& name,size_t off,size_t total,const void* p,size_t bytes) override {
        assert(name==(fp?"2.E.fp4":"2.E.q2") && bytes==stride(inter[2][r],fp) && off==5*bytes && total==128*bytes);
        unsigned width=inter[2][r],lo=0;
        for (unsigned i=0;i<r;i++) lo+=inter[2][i];
        auto data=static_cast<const uint8_t*>(p);
        size_t pitch=fp?32:16;
        std::vector<uint8_t> code(hidden*inner/2),exp(hidden*inner/32);
        for (unsigned j=0;j<3;j++) {
            auto key=std::string("layers.2.ffn.experts.5.w")+"132"[j];
            unsigned cols=j==2?inner:hidden,rows=j==2?hidden:inner;
            assert(matrix(st,key+".weight","I8",rows,cols/2,code.size(),code.data()));
            assert(matrix(st,key+".scale","F8_E8M0",rows,cols/32,exp.size(),exp.data()));
            unsigned k=j==2?width:hidden,n=j==2?hidden:width,groups=k*n/64;
            for (unsigned y=0;y<n;y++) for (unsigned g=0;g<k/64;g++) {
                unsigned at=(y/64)*k+g*64+y%64;
                size_t src=((j==2?y*inner+lo:(y+lo)*hidden)/64)+g;
                auto c=code.data()+src*32,e=exp.data()+src*2;
                auto w=data+(groups*j+at)*pitch,s=data+(3*pitch+2*j)*groups+2*at;
                float expected[64];
                if (fp) reference(c,e,expected);
                else {
                    uint32_t q[4]; _Float16 d;
                    assert(pack(c,e,64,q,&d));
                    for (unsigned i=0;i<64;i++) expected[i]=unpack(q,&d,i);
                }
                for (unsigned h=0;h<2;h++) {
                    _Float16 half; std::memcpy(&half,s,2);
                    float scale=fp?as_float(b6::half_scale(s[h])):float(half);
                    for (unsigned i=0;i<8;i++) {
                        uint32_t v=fp?b6::fp4(word(w+h*16+(i/2)*4),i%2):b6::q2(word(w+h*8+(i/4)*4),i%4);
                        for (unsigned b=0;b<4;b++) {
                            float got=float(int8_t(v>>(8*b)))*scale;
                            assert(word(&got)==word(&expected[32*h+i*4+b]));
                            ++checked;
                        }
                    }
                }
            }
        }
        return true;
    }
};
}
int main(int argc,char** argv) {
    Check c;
    assert(argc==2 && c.st.open(argv[1]));
    for (bool fp:{true,false}) {
        c.fp=fp; c.checked=0;
        assert(expert(c.st,2,5,c,fp));
        assert(c.checked==3*hidden*inner);
        std::printf("MEASURED %s %zu weights bit exact (layer 2 expert 5)\n",fp?"FP4/ggml":"Q2/CPU",c.checked);
    }
}
