// SPDX-License-Identifier: AGPL-3.0-only
// Only loaded by the experimental Preview path. Score normalization is joint across
// both zones; never merge already normalized local and historical outputs.
#include "ops/kernels/q4/q4_dev.hiph"
#include "tools/q4/lastkv/step.hpp"
#define VJL_ENGINE 1
#include "tools/q4/lastkv/consumer.cpp"
using namespace vegajet::q4;
extern "C" __global__ __launch_bounds__(128) void vj_lastkv_step(const LastKVStep a) {
    const unsigned h=blockIdx.x,m=blockIdx.y,t=threadIdx.x;
    const auto& f=a.attn;
    if(h>=f.q_heads || m>=f.M)return;
    const unsigned sid=VJ_GLOBAL_PTR(const uint32_t,f.seq_ids)[m],p=VJ_GLOBAL_PTR(const uint32_t,f.positions)[m];
    const unsigned nb=(p+1)/4, limit=f.idx_budget/4; const bool sparse=nb>limit;
    const unsigned count=sparse?f.idx_budget+(p+1)%4:p+1;
    const uint32_t* blocks=VJ_GLOBAL_PTR(const uint32_t,f.top_blocks)+m*limit;
    // One resident LDS token list per consumer head, expanded from its own index.
    __shared__ int token[kDenseScoreStride];
    __shared__ Work scratch;
    for(unsigned i=t;i<count;i+=128)
        token[i]=!sparse?i:(i<f.idx_budget?blocks[i/4]*4+i%4:nb*4+i-f.idx_budget);
    __syncthreads();
    LastKVConsumerArgs b=a.w;
    // Make the HSA global address space explicit for parameter-sourced pointers.
    // ids and output below are LDS pointers and must not go through this macro.
#define VJ_LK_W(field) b.field=VJ_GLOBAL_PTR(const float,uintptr_t(a.w.field))
    VJ_LK_W(nope); VJ_LK_W(ra); VJ_LK_W(rb); VJ_LK_W(mv);
    VJ_LK_W(qw1); VJ_LK_W(qw3); VJ_LK_W(qw2); VJ_LK_W(ow1); VJ_LK_W(owq); VJ_LK_W(ow2);
#undef VJ_LK_W
    const size_t row=size_t(m)*f.q_heads+h;
    b.ids=token;b.heads=16;b.dim=256;b.rotary=64;b.rank=128;b.chunk=lk::window;b.sink=lk::sink;
    b.ring=lk::ring;b.packed=1;b.first_head=f.q_head0+h;b.count_heads=1;b.position=p;b.selected_count=count;
    b.own_first=f.kv0;b.own_heads=f.kv_n;b.q=VJ_GLOBAL_PTR(const float,f.q_gate)+row*512;b.gate=b.q+256;
    b.ok=VJ_GLOBAL_PTR(const uint8_t,f.k_cache)+size_t(sid)*lk::rows*f.kv_n*kPackKey;
    b.ov=VJ_GLOBAL_PTR(const uint8_t,f.v_cache)+size_t(sid)*lk::rows*f.kv_n*kPackValue;
    b.dk=VJ_GLOBAL_PTR(const uint8_t,uintptr_t(a.w.dk))+size_t(sid)*f.max_seq*2*kPackKey;
    b.dv=VJ_GLOBAL_PTR(const uint8_t,uintptr_t(a.w.dv))+size_t(sid)*f.max_seq*2*kPackValue;
    b.scores=VJ_GLOBAL_PTR(float,uintptr_t(a.w.scores))+row*kDenseScoreStride;
    __shared__ float out[256];b.out=out;
    run(b,0,t,128,scratch);
    __syncthreads();
    for(unsigned c=t;c<256;c+=128){
        size_t j=row*256+c;
        quant32_halfwave(out[c],VJ_GLOBAL_PTR(int8_t,f.out_xq)+j,
            (c&31)?nullptr:VJ_GLOBAL_PTR(float,f.out_xd)+j/32,(c&31)?nullptr:VJ_GLOBAL_PTR(int32_t,f.out_xs)+j/32);
    }
}
