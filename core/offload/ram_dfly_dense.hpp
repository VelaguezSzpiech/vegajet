// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_dfly_image.hpp"
#include <algorithm>
#include <cfenv>

namespace vegajet::ram::dfly {
// W11 mktile/tile_port dense ABI, built directly from the B6 checkpoint.
// The target supplies its own output_norm, embedding rows and LM head.
class DenseImage {
    const SafetensorsSet& st;
    ImageSink& sink;
    using Cuts=std::array<unsigned,4>;
    static constexpr Cuts heads{0,3,6,8}, correction{0,1792,3584,5120}, fusion{0,1728,3456,5120};
    static float bf(uint16_t bits) {
        uint32_t word=uint32_t(bits)<<16;
        float value;
        std::memcpy(&value,&word,4);
        return value;
    }
    bool all(const std::string& name,const void* p,size_t bytes) {
        for (unsigned r=0;r<3;r++) if (!sink.put(r,name,0,bytes,sink.metadata_only()?nullptr:p,bytes)) return false;
        return true;
    }
    bool small(const std::string& key,const std::string& dest,unsigned rows,unsigned cols=0,bool gate=false) {
        auto t=st.tensor("model."+key);
        size_t n=size_t(rows)*std::max(1u,cols);
        if (!t || t->n_dims!=(cols ? 2u : 1u) || t->ne[0]!=rows || (cols && t->ne[1]!=cols)) return false;
        if (sink.metadata_only()) {
            size_t bytes=t->dtype=="BF16" ? 2*n : (!gate && t->dtype=="F32" ? 4*n : 0);
            return bytes && t->n_bytes==bytes && all(dest,nullptr,gate?2*n:4*n);
        }
        std::vector<float> v(n);
        if (t->dtype=="BF16") {
            std::vector<uint16_t> b(n);
            if (t->n_bytes!=2*n || !st.read(*t,b.data())) return false;
            if (gate) return all(dest,b.data(),2*n);
            std::transform(b.begin(),b.end(),v.begin(),bf);
        } else if (gate || t->dtype!="F32" || t->n_bytes!=4*n || !st.read(*t,v.data())) return false;
        return all(dest,v.data(),4*n);
    }
    // Tiled codes [R/64][C/32][64][32], scales [R/64][C/64][64][2].
    // A row concatenation can be streamed in pieces because each cut is 64-aligned.
    bool quant(const std::string& key,const std::string& dest,unsigned rows,unsigned cols,
               Cuts cut={},bool columns=false,unsigned offset=0,unsigned total=0,bool swap=false) {
        bool plan=sink.metadata_only();
        size_t elements=size_t(rows)*cols;
        std::vector<uint16_t> v(plan?0:elements);
        if (!matrix(st,key+".weight","BF16",rows,cols,2*elements,plan?nullptr:v.data())) return false;
        for (unsigned r=0;r<3;r++) {
            size_t lo=cut[r],width=cut[r+1]-lo;
            size_t nr=width && !columns ? width : rows,nc=width && columns ? width : cols;
            size_t base=offset*nc, full=total ? total*nc : nr*nc;
            if (plan) {
                if (!sink.put(r,dest,base,full,nullptr,nr*nc) ||
                    !sink.put(r,dest+".s",base/16,full/16,nullptr,nr*nc/16)) return false;
                continue;
            }
            std::vector<int8_t> codes(nr*nc);
            std::vector<_Float16> scales(nr*nc/32);
            for (size_t i=0;i<nr;i++) for (size_t g=0;g<nc/32;g++) {
                size_t col=g*32+(columns ? lo : 0);
                if (swap) col=(col+cols/2)%cols;
                size_t start=(i+(columns ? 0 : lo))*cols+col;
                size_t block=(i/64*(nc/32)+g)*64+i%64;
                float peak=0;
                for (unsigned j=0;j<32;j++) {
                    float a=bf(v[start+j]);
                    if (!std::isfinite(a)) return false;
                    peak=std::max(peak,std::abs(a));
                }
                _Float16 scale=_Float16(peak/127.f);
                if (!std::isfinite(float(scale))) return false;
                scales[((i/64*(nc/64)+g/2)*64+i%64)*2+g%2]=scale;
                float d=std::max(1e-30f,float(scale));
                for (unsigned j=0;j<32;j++)
                    codes[32*block+j]=int8_t(std::clamp(std::nearbyint(bf(v[start+j])/d),-127.f,127.f));
            }
            for (unsigned card=r;card<(width ? r+1 : 3);card++) {
                if (!sink.put(card,dest,base,full,codes.data(),codes.size()) ||
                    !sink.put(card,dest+".s",base/16,full/16,scales.data(),2*scales.size())) return false;
            }
            if (!width) break;
        }
        return true;
    }
    bool attention(const std::string& p,const std::string& d) {
        Cuts q{},o{};
        for (unsigned i=0;i<4;i++) { q[i]=heads[i]*4096; o[i]=heads[i]*1024; }
        return quant(p+"wq_b",d+"wq_b",32768,1280,q) && quant(p+"wo_a",d+"wo_a",8192,4096,o) &&
               quant(p+"wo_b",d+"wo_b",hidden,8192,o,true) &&
               small(p+"q_norm.weight",d+"q_norm.weight",1280) && small(p+"kv_norm.weight",d+"kv_norm.weight",512) &&
               small(p+"attn_sink",d+"attn_sink",64);
    }
  public:
    DenseImage(const SafetensorsSet& source,ImageSink& dst):st(source),sink(dst) {}
    bool layer(unsigned l) {
        if (l>=3 || std::fegetround()!=FE_TONEAREST) return false;
        auto d=std::to_string(l)+".", p="layers."+d;
        auto a=p+"attn.", s=p+"ffn.shared_experts.";
        Cuts cut{0,inter[l][0],inter[l][0]+inter[l][1],inner};
        for (std::string part:{"attn","ffn"}) {
            auto hc="hc_"+part+"_",norm=part+"_norm.weight";
            if (!small(p+norm,d+norm,hidden) || !small(p+hc+"fn",d+hc+"fn",24,4*hidden) ||
                !small(p+hc+"base",d+hc+"base",24) || !small(p+hc+"scale",d+hc+"scale",3)) return false;
        }
        return quant(a+"wq_a",d+"qkv",1280,hidden,{},false,0,1792) &&
               quant(a+"wkv",d+"qkv",512,hidden,{},false,1280,1792) && attention(a,d) &&
               quant(s+"w1",d+"sh1",inner,hidden,cut) && quant(s+"w3",d+"sh3",inner,hidden,cut) &&
               quant(s+"w2",d+"sh2",hidden,inner,cut,true) &&
               small(p+"ffn.gate.weight",d+"gate",128,hidden,true) && small(p+"ffn.gate.bias",d+"ffn.gate.bias",128);
    }
    bool ends() {
        if (std::fegetround()!=FE_TONEAREST) return false;
        std::string p="hidden_correction.", a=p+"attention.";
        // B6 compressed RoPE, YaRN turns 32/1, original 65536, factor 16.
        float freq[32];
        double theta=160000., tau=2*std::acos(-1.);
        auto turn=[&](double n){return 32*std::log(65536/(tau*n))/std::log(theta);};
        float lo=std::floor(turn(32)),hi=std::ceil(turn(1));
        for (unsigned j=0;j<32;j++) {
            float f=1.f/std::pow(float(theta),float(j)/32);
            float keep=1-std::clamp((j-lo)/(hi-lo),0.f,1.f);
            freq[j]=f/16*(1-keep)+f*keep;
        }
        return all("freq",freq,sizeof freq) && small("final_norm.weight","final_norm",hidden) &&
               small("mtp_fusion.enorm.weight","enorm.weight",hidden) && small("mtp_fusion.hnorm.weight","hnorm.weight",hidden) &&
               small("mtp_fusion.gate","gate.f",hidden) && quant("mtp_fusion.eh_proj","eh",hidden,2*hidden,fusion,false,0,0,true) &&
               small(p+"hidden_norm.weight","c.hidden_norm.weight",hidden) && small(p+"embed_norm.weight","c.embed_norm.weight",hidden) &&
               quant(p+"gate_proj","c.g",hidden,2*hidden,correction) && quant(p+"up_proj","c.u",hidden,2*hidden,correction) &&
               quant(p+"down_proj","c.d",hidden,hidden,correction,true) &&
               quant(a+"q_in","c.rest",1280,2*hidden,{},false,0,1856) && quant(a+"kv_in","c.rest",512,2*hidden,{},false,1280,1856) &&
               quant(a+"block_gate","c.rest",64,2*hidden,{},false,1792,1856) && attention(a,"c.") &&
               small(a+"block_gate_bias","c.block_gate_bias",64,16) && small(a+"block_rel_bias","c.block_rel_bias",64,16) &&
               small(a+"block_sink","c.block_sink",64);
    }
};
} // namespace vegajet::ram::dfly
