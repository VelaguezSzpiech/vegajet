// SPDX-License-Identifier: AGPL-3.0-only
// Test-only adapter for VegaJet's existing SIMT emulator. Exercise the SAME batched
// kernarg + interleaved q/g + selected block expansion + quantized output as HSA.
#define Q4_EMU
#define VJ_Q4_LONG_QSA 1
#include "ops/kernels/q4/vj_q4_lastkv.hip"
#include <vector>
#include <algorithm>
extern "C" int vj_lastkv_consumer_emu(const LastKVConsumerArgs* p){
    const auto& a=*p; int lim=a.selected_count-(a.position+1)%4;
    if(!a.packed || a.dim!=256 || a.chunk!=lk::window || a.sink!=lk::sink ||
       a.ring!=lk::ring || lim<=0 || lim%4 || (a.position+1)/4<=lim/4) return 1;
    std::vector<uint32_t> blocks(lim/4);
    for(int i=0;i<lim;++i){
        if(i%4==0) blocks[i/4]=a.ids[i]/4;
        if(a.ids[i]!=int(4*blocks[i/4])+i%4)return 2;
    }
    for(int i=lim;i<a.selected_count;++i)if(a.ids[i]!=((a.position+1)/4)*4+i-lim)return 3;
    std::vector<float> qg(a.count_heads*512),xd(a.count_heads*8);
    std::vector<int8_t> xq(a.count_heads*256);
    std::vector<int32_t> xs(a.count_heads*8);
    std::vector<float> scores(size_t(a.count_heads)*kDenseScoreStride);
    for(int h=0;h<a.count_heads;++h){
        std::copy_n(a.q+h*256,256,qg.data()+h*512);
        std::copy_n(a.gate+h*256,256,qg.data()+h*512+256);
    }
    uint32_t sid=0,pos=a.position;
    LastKVStep s{};s.w=a;s.w.scores=scores.data();auto& f=s.attn;
    f.M=1;f.q_heads=a.count_heads;f.q_head0=a.first_head;f.kv0=a.own_first;f.kv_n=a.own_heads;
    f.idx_budget=lim;f.max_seq=pos+1u;f.positions=uintptr_t(&pos);f.seq_ids=uintptr_t(&sid);
    f.top_blocks=uintptr_t(blocks.data());f.k_cache=uintptr_t(a.ok);f.v_cache=uintptr_t(a.ov);
    f.q_gate=uintptr_t(qg.data());f.out_xq=uintptr_t(xq.data());f.out_xd=uintptr_t(xd.data());f.out_xs=uintptr_t(xs.data());
    emu::launch(f.q_heads,1,1,128,[&]{vj_lastkv_step(s);});
    for(size_t g=0;g<xs.size();++g){
        int l=0,h=0;for(int i=0;i<32;++i){int v=xq[g*32+i];(i<16?l:h)+=v;a.out[g*32+i]=v*xd[g];}
        if(uint32_t(xs[g])!=((unsigned(l)&65535u)|(unsigned(h)<<16)))return 4;
    }
    return 0;
}
