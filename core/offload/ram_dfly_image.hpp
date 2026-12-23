// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/safetensors_reader.hpp"
#include "ram_dfly_q2.hpp"
#include <array>
#include <cstring>
#include <vector>

namespace vegajet::ram::dfly {
// W11 engine_f3 TP3 cuts. These describe the draft only, not target routes.
inline constexpr unsigned inter[3][3]={{768,768,768},{768,768,768},{640,896,768}};
inline constexpr unsigned hidden=5120, inner=2304;
constexpr size_t stride(unsigned n,bool fp4=false) { return size_t(3)*n*hidden/64*(fp4?34:18); }

// One upload is borrowed for the duration of put(). A false return aborts
// the entire load. Never publish partial images. No intermediate disk pack.
struct ImageSink {
    virtual ~ImageSink()=default;
    // Planning validates every checkpoint shape but passes no payload.
    virtual bool metadata_only() const { return false; }
    virtual bool put(unsigned rank,const std::string& name,size_t offset,size_t total,
                     const void* src,size_t bytes)=0;
};

inline bool matrix(const SafetensorsSet& st,const std::string& key,const char* dtype,
                   size_t rows,size_t cols,size_t bytes,void* out) {
    auto t=st.tensor("model."+key);
    return t && t->dtype==dtype && t->n_dims==2 && t->ne[0]==rows && t->ne[1]==cols &&
           t->n_bytes==bytes && (!out || st.read(*t,out));
}

// Three code planes in gate/up/down order, then three scale planes. Tile
// [row/64][group64][row%64]: four u32 code words and one f16 scale per lane.
// This is NOT compatible with w11's original FP4 binary or target IQ kernels.
inline bool expert(const SafetensorsSet& st,unsigned layer,unsigned id,ImageSink& dst,bool fp4=false) {
    if (layer>=3 || id>=128) return false;
    constexpr size_t elements=size_t(hidden)*inner;
    const bool plan=dst.metadata_only();
    std::vector<uint8_t> code(plan?0:elements/2), exp(plan?0:elements/32);
    std::array<std::vector<uint8_t>,3> images;
    if (!plan) for (unsigned r=0;r<3;r++) images[r].resize(stride(inter[layer][r],fp4));
    const auto base=std::to_string(layer)+".";
    for (unsigned j=0;j<3;j++) {
        const auto key="layers."+base+"ffn.experts."+std::to_string(id)+".w"+"132"[j];
        unsigned rows=j==2 ? hidden : inner, cols=j==2 ? inner : hidden;
        if (!matrix(st,key+".weight","I8",rows,cols/2,elements/2,plan?nullptr:code.data()) ||
            !matrix(st,key+".scale","F8_E8M0",rows,cols/32,elements/32,plan?nullptr:exp.data())) return false;
        if (plan) continue;
        unsigned lo=0;
        for (unsigned r=0;r<3;r++) {
            unsigned width=inter[layer][r];
            unsigned nr=j==2 ? hidden : width, nc=j==2 ? width : hidden;
            size_t groups=size_t(nr)*nc/64;
            size_t pitch=fp4?32:16;
            auto* words=images[r].data()+pitch*groups*j;
            auto* scales=images[r].data()+(3*pitch+2*j)*groups;
            for (size_t row=0;row<nr;row++) {
                size_t start=j==2 ? row*cols+lo : (row+lo)*cols;
                for (unsigned g=0;g<nc/64;g++) {
                    size_t src=start/64+g;
                    size_t tile=(row/64*(nc/64)+g)*64+row%64;
                    if (fp4) {
                        // Each word holds four low then four high nibble columns.
                        if (exp[2*src]==255 || exp[2*src+1]==255) return false;
                        for (unsigned i=0;i<32;i++) {
                            unsigned col=(i/4)*8+i%4;
                            auto nibble=[&](unsigned c){return (code[src*32+c/2]>>(4*(c%2)))&15;};
                            words[tile*32+i]=uint8_t(nibble(col)|(nibble(col+4)<<4));
                        }
                        std::memcpy(scales+2*tile,exp.data()+2*src,2);
                        continue;
                    }
                    uint32_t w[4]; _Float16 s;
                    if (!pack(code.data()+32*src,exp.data()+2*src,64,w,&s)) return false;
                    std::memcpy(words+16*tile,w,16);
                    std::memcpy(scales+2*tile,&s,2);
                }
            }
            lo+=width;
        }
    }
    for (unsigned r=0;r<3;r++) {
        size_t bytes=stride(inter[layer][r],fp4);
        if (!dst.put(r,base+(fp4?"E.fp4":"E.q2"),id*bytes,128*bytes,plan?nullptr:images[r].data(),bytes)) return false;
    }
    return true;
}
} // namespace vegajet::ram::dfly
