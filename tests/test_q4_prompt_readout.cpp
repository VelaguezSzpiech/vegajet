// SPDX-License-Identifier: AGPL-3.0-only
// Test the head slice through the real compiled-as-C++ wave64 kernel sources,
// including 60/64-way final ranking and TP vocabulary offsets. No GPU or weights.
#define Q4_EMU
#include "tools/q4/q4_transfer.hpp"
#include "tools/q4/q4_native_format.hpp"
#include "ops/kernels/q4/vj_q4_kquant.hip"
#include "ops/kernels/q4/vj_q4_hc_ple.hip"
#include "ops/kernels/q4/vj_q4_mix.hip"
#include <vector>
#include <cstdio>
#include <cstring>

namespace {
using namespace vegajet::q4;
uint64_t ptr(const void* p) { return reinterpret_cast<uint64_t>(p); }
uint32_t rand32(uint32_t& s) { s=s*1664525u+1013904223u; return s; }
struct Results {
    std::vector<uint32_t> part_i, ids;
    std::vector<float> p1, p2, best, margin;
    explicit Results(uint32_t m) : part_i(m*64), ids(m), p1(m*64), p2(m*64), best(m), margin(m) {}
    void finish(uint32_t m, uint32_t parts) {
        ArgmaxFinalKA a{ptr(p1.data()),ptr(part_i.data()),ptr(p2.data()),ptr(ids.data()),ptr(best.data()),ptr(margin.data()),m,parts};
        emu::launch(m,1,1,64,[&]{vj_q4_argmax_final(a);});
    }
};
bool one(uint32_t m, uint32_t fmt, bool ties, bool default_head=false) {
    constexpr uint32_t vocab=193u, offset=12037u;
    std::vector<uint8_t> weights(vocab*(fmt==kWFmtQ8?2048:1024)), high(vocab*512);
    std::vector<uint16_t> scales(vocab*128);
    uint32_t rng=m*131+fmt;
    for (auto& x:weights) x=rand32(rng)>>24;
    for (auto& x:high) x=rand32(rng)>>24;
    for (auto& x:scales) x=f32_to_f16_bits(float(int32_t(rand32(rng)>>23)-256)*0.0001f);
    std::vector<int8_t> q(size_t(m)*kD);
    for (auto& x:q) x=int8_t(rand32(rng)>>24);
    std::vector<float> d(m*64);
    for(auto& x:d) x=float((rand32(rng)>>24)+1)*.0001f;
    if(ties) std::fill(q.end()-kD,q.end(),int8_t(0));
    std::vector<int32_t> sums(m*64);
    for (size_t g=0;g<sums.size();++g) {
        int32_t a=0,b=0;
        for(uint32_t i=0;i<16;++i){a+=q[g*32+i];b+=q[g*32+16+i];}
        sums[g]=int32_t(uint32_t(uint16_t(a)) | (uint32_t(uint16_t(b))<<16));
    }
    auto run=[&](HeadSlice h,Results& res) {
        const auto n=h.rows;
        uint32_t parts=64;
        if(fmt==kWFmtQ6K){
            LmHeadQ6KKA a{ptr(weights.data()),ptr(high.data()),ptr(scales.data()),ptr(q.data())+h.quant_offset(),
                ptr(d.data())+h.scales_offset(),ptr(sums.data())+h.sums_offset(),ptr(res.p1.data()),ptr(res.part_i.data()),ptr(res.p2.data()),0,n,vocab,offset,0};
            if(n==1) emu::launch(64,1,1,1024,[&]{vj_q4_head_retain(a);});
            else if(n==3) emu::launch(64,1,1,1024,[&]{vj_q4_head_three(a);});
            else if(default_head) {
                // No VJ_Q4_MIX_HEAD, HEAD16, or OLD_* flags: use precisely
                // the default Q6K vocab kernel for each native row count.
                if (n==2) emu::launch(64,1,1,1024,[&]{vj_q4_head_two(a);});
                else if (n==5) emu::launch(64,1,1,1024,[&]{vj_q4_head_five(a);});
                else if (n==6) emu::launch(64,1,1,1024,[&]{vj_q4_head_six(a);});
                else if (n>=5) emu::launch(64,(n+7)/8,1,1024,[&]{vj_q4_head_signed8(a);});
                else emu::launch(64,(n+3)/4,1,1024,[&]{vj_q4_lm_head_m4_q6k(a);});
            }
            else {
                parts=60;
                const unsigned tile=n==30?15:16;
                emu::launch(parts,(n+tile-1)/tile,1,1024,[&]{if(tile==15) vj_q4_mix_head15(a);else vj_q4_mix_head16(a);});
            }
        }else{
            LmHeadKA a{ptr(weights.data()),ptr(scales.data()),ptr(q.data())+h.quant_offset(),
                ptr(d.data())+h.scales_offset(),ptr(sums.data())+h.sums_offset(),ptr(res.p1.data()),ptr(res.part_i.data()),ptr(res.p2.data()),0,n,vocab,offset,fmt};
            if(n==1) emu::launch(64,1,1,256,[&]{if(fmt==kWFmtQ4) vj_q4_lm_head_q4(a);else vj_q4_lm_head_q8(a);});
            else emu::launch(64,(n+7)/8,1,256,[&]{if(fmt==kWFmtQ4) vj_q4_lm_head_m8_q4(a);else vj_q4_lm_head_m8_q8(a);});
        }
        res.finish(n,parts);
    };
    Results all(m),last(1);
    run({0,m},all);
    run(prompt_readout(m,1,HeadRead::final_prompt,true,true,false,false),last);
    if(all.ids.back()!=last.ids[0] || memcmp(&all.best.back(),last.best.data(),sizeof(float)) || memcmp(&all.margin.back(),last.margin.data(),sizeof(float))) {
        std::fprintf(stderr,"row mismatch M=%u fmt=%u tie=%d default_head=%d\n",m,fmt,int(ties),int(default_head)); return false;
    }
    return true;
}
}
int main() {
    using namespace vegajet::q4;
    for(unsigned m:{1u,2u,32u,128u}) for(unsigned seq:{1u,2u}) for(unsigned mask=0;mask<32;++mask){
        bool request=mask&1,on=mask&2,logits=mask&4,verify=mask&8,all=mask&16;
        auto s=prompt_readout(m,seq,request?HeadRead::final_prompt:HeadRead::all,on,logits,verify,all);
        bool narrow=request&&on&&logits&&!verify&&!all&&seq==1&&m>1;
        if(s.rows!=(narrow?1:m)||s.first!=(narrow?m-1:0)) return 1;
    }
    for (auto wanted:{HeadRead::all,HeadRead::prompt_chunk,HeadRead::final_prompt})
        for(unsigned rows:{0u,1u,7u,8u,128u,129u}) for(unsigned seq:{1u,2u}) for(unsigned mask=0;mask<16;++mask) {
            const bool ok=mask==1 && wanted!=HeadRead::all && seq==1 && rows>=8 && rows<=128;
            if(tiled_prefill_eligible(mask&1,wanted,mask&2,mask&4,mask&8,seq,rows)!=ok) return 1;
        }
    uint32_t seq[]={4,5,6}, broken[]={4,5,4}, wrap[]={UINT32_MAX,0};
    if(!contiguous_prompt(seq,3)||contiguous_prompt(seq,0)||contiguous_prompt(broken,3)||contiguous_prompt(wrap,2)) return 1;
    if(!transfer_enabled("1")||transfer_enabled("0")||transfer_enabled(nullptr)||transfer_enabled("true")||transfer_enabled("10")) return 1;
    if (!native_ple_range(160003584,160003563,21) || native_ple_range(8,-1,1) || native_ple_range(8,7,2) ||
        native_ple_range(8,1,0) || native_ple_range(8,INT64_MAX,INT64_MAX)) return 1;
    using T=vegajet::GgmlType;
    if(!native_token_format(uint32_t(T::IQ4_NL))||native_token_format(uint32_t(T::Q5_K))||
       !native_ple_format(uint32_t(T::Q8_0))||native_ple_format(uint32_t(T::IQ4_NL))||
       !native_gate_up(uint32_t(T::Q4_K),uint32_t(T::Q4_K))||native_gate_up(uint32_t(T::IQ4_XS),uint32_t(T::IQ4_XS))||
       native_gate_up(uint32_t(T::Q5_K),uint32_t(T::Q4_K))||!native_down(uint32_t(T::Q6_K))||native_down(uint32_t(T::Q4_K))) return 1;
    for(unsigned mask=0;mask<8;++mask)
        if(pair_index_eligible(mask&1,mask&2,mask&4?kWFmtBF16:kWFmtQ8,kWFmtBF16,512,128,kD,kD)!=(mask==7)) return 1;
    if(pair_index_eligible(true,true,kWFmtBF16,kWFmtBF16,128,128,kD,kD)) return 1;
    for(unsigned m:{3u,17u,30u,32u}) if(!one(m,kWFmtQ6K,false)||!one(m,kWFmtQ6K,true)) return 1;
    for(unsigned f:{kWFmtQ8,kWFmtQ4}) if(!one(9,f,false)||!one(9,f,true)) return 1;
    for(unsigned m:{2u,4u,5u,6u,9u,17u,32u,128u}) if(!one(m,kWFmtQ6K,false,true)||!one(m,kWFmtQ6K,true,true)) return 1;
    std::puts("PASS: 256 output contracts, dispatch gates, and 28 real head/argmax A/B cases including default Q6K heads, M=128 and exact ties");
}
