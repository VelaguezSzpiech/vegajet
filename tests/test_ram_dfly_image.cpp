// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_dfly_image.hpp"
#include <cassert>
#include <cstdio>
using namespace vegajet;
using namespace vegajet::ram::dfly;
struct Check final : ImageSink {
    SafetensorsSet st;
    unsigned layer=2,id=5,calls=0;
    bool put(unsigned r,const std::string& name,size_t off,size_t total,const void* p,size_t bytes) override {
        assert(name=="2.E.q2" && r==calls++ && off==id*bytes && total==128*bytes);
        unsigned width=inter[layer][r],lo=0;
        for (unsigned k=0;k<r;k++) lo+=inter[layer][k];
        assert(bytes==stride(width));
        auto data=static_cast<const unsigned char*>(p);
        for (unsigned j=0;j<3;j++) {
            auto key=std::string("model.layers.2.ffn.experts.5.w")+"132"[j];
            auto w=st.tensor(key+".weight"),s=st.tensor(key+".scale");
            assert(w && s);
            unsigned nc=j==2 ? width : hidden,nr=j==2 ? hidden : width;
            size_t groups=size_t(nc)*nr/64;
            for (auto row:{0u,63u,64u,nr-1}) for (auto col:{0u,64u,nc-64}) {
                size_t src=j==2 ? row*inner+lo+col : (row+lo)*hidden+col;
                uint8_t c[32],e[2];
                assert(st.read_range(*w,src/2,c,32) && st.read_range(*s,src/32,e,2));
                uint32_t expected[4]; _Float16 scale;
                assert(pack(c,e,64,expected,&scale));
                size_t at=(row/64)*nc+col+row%64;
                assert(!std::memcmp(data+16*(j*groups+at),expected,16));
                assert(!std::memcmp(data+48*groups+2*(j*groups+at),&scale,2));
            }
        }
        return true;
    }
};
int main(int argc,char** argv) {
    Check c;
    size_t bytes=0;
    for (auto& layer:inter) for (auto n:layer) bytes+=128*stride(n);
    assert(bytes==size_t(13589544960ULL/64*18));
    assert(!expert(c.st,3,5,c) && !expert(c.st,0,128,c));
    if (argc==2) {
        if (!c.st.open(argv[1])) { std::fprintf(stderr,"%s\n",c.st.error().c_str());return 1; }
        assert(expert(c.st,2,5,c) && c.calls==3);
        std::printf("PASS real draft Q2 TP3, DERIVED total experts %zu B\n",bytes);
    }
}
