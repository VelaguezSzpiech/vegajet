// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_interp_qwen4exp.hpp"
#include "ops/kernels/vj_vm_math.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace vegajet::vminterp {
namespace {
namespace m = vegajet::vmmath;
bool fail(std::string* why, const char* text) { if (why) *why = text; return false; }
bool product(uint64_t a, uint64_t b, uint64_t& out) {
    if (b && a > std::numeric_limits<uint64_t>::max() / b) return false;
    out = a * b;
    return out <= std::numeric_limits<uint64_t>::max() / sizeof(float);
}
void quant_q8_cpu(const float* src, uint32_t cols, int8_t* q, float* sc) {
    const uint32_t nb = (cols + 31u) >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t base = b * 32u, n = std::min(32u, cols - base);
        float mx = 0.0f;
        for (uint32_t j = 0; j < n; ++j) mx = std::max(mx, std::fabs(src[base + j]));
        const float d = mx * (1.0f / 127.0f), id = mx > 0.0f ? 127.0f / mx : 0.0f;
        for (uint32_t j = 0; j < n; ++j) {
            const int v = static_cast<int>(std::nearbyint(src[base + j] * id));
            q[base + j] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
        sc[b] = d;
    }
}
}
bool run_op_qwen4exp(Memory& mem, const vm::VjVmOpDesc& op, std::string* why, bool* handled) {
    const bool own = op.opcode == vm::HcNorm || op.opcode == vm::HcActScale || op.opcode == vm::HcReduce ||
        op.opcode == vm::HcPost || op.opcode == vm::GdnConv || op.opcode == vm::GdnDelta ||
        op.opcode == vm::GatedDelta || op.opcode == vm::PleGate || op.opcode == vm::PleConv;
    if (handled) *handled = own;
    if (!own) return true;
    if (op.opcode == vm::GdnDelta) {
        const auto g = *mem.ptr<vm::GdnDesc>(op.ptr0);
        uint64_t q, v, state;
        if (!g.nk || !g.nv || !g.dk || !g.dv || !product(g.nk,g.dk,q) || !product(g.nv,g.dv,v) ||
            !product(v,g.dk,state) || q > (std::numeric_limits<uint64_t>::max()/sizeof(float)-v)/2)
            return fail(why,"GdnDelta: invalid dimensions");
        const float* conv=mem.ptr<float>(g.conv,2*q+v); const float* alpha=mem.ptr<float>(g.alpha,g.nv);
        const float* beta=mem.ptr<float>(g.beta,g.nv); const float* bias=mem.ptr<float>(g.dt_bias,g.nv);
        const float* a=mem.ptr<float>(g.a,g.nv); float* s=mem.ptr<float>(g.state,state); float* out=mem.ptr<float>(g.out,v);
        for (uint32_t h=0;h<g.nv;++h) {
            uint32_t kh=h%g.nk; float qs=0,ks=0;
            for(uint32_t i=0;i<g.dk;++i) { float x=conv[uint64_t(kh)*g.dk+i], y=conv[q+uint64_t(kh)*g.dk+i]; qs=std::fma(x,x,qs); ks=std::fma(y,y,ks); }
            for(uint32_t j=0;j<g.dv;++j) out[uint64_t(h)*g.dv+j]=m::gdn_column(conv,alpha,beta,bias,a,s,g.nk,g.nv,g.dk,g.dv,h,j,m::l2_inv(qs,g.eps),m::l2_inv(ks,g.eps));
        }
        return true;
    }
    if (op.opcode == vm::GatedDelta) {
        const auto d=*mem.ptr<vm::DeltaDesc>(op.ptr0); uint64_t n;
        if (!d.key_dim || !d.value_dim || !product(d.key_dim,d.value_dim,n)) return fail(why,"GatedDelta: invalid dimensions");
        const float* q=mem.ptr<float>(d.q,d.key_dim); const float* k=mem.ptr<float>(d.k,d.key_dim);
        const float* v=mem.ptr<float>(d.v,d.value_dim); const float* g=mem.ptr<float>(d.gates,2);
        float* s=mem.ptr<float>(d.state,n); float* out=mem.ptr<float>(d.out,d.value_dim);
        for(uint32_t c=0;c<d.value_dim;++c) { float pred=0,sum=0;
            for(uint32_t i=0;i<d.key_dim;++i) pred=std::fma(s[uint64_t(i)*d.value_dim+c],k[i],pred);
            float delta=g[1]*(v[c]-g[0]*pred);
            for(uint32_t i=0;i<d.key_dim;++i) { auto& x=s[uint64_t(i)*d.value_dim+c]; x=std::fma(k[i],delta,g[0]*x); sum=std::fma(x,q[i],sum); } out[c]=sum;
        } return true;
    }
    if (op.opcode == vm::HcActScale) {
        if (!op.cols || !op.aux0) return fail(why,"HcActScale: invalid dimensions");
        const float* x=mem.ptr<float>(op.ptr0,op.cols);
        float* y=op.ptr1?mem.ptr<float>(op.ptr1,op.cols):nullptr;
        std::vector<float> tmp(op.cols);
        for(uint32_t i=0;i<op.cols;++i){tmp[i]=m::hc_act_scale(x[i],op.aux0); if(y)y[i]=tmp[i];}
        if((op.flags&vm::CanonicalQ8_1)&&op.ptr2&&op.ptr3){
            const uint32_t nb=(op.cols+31u)>>5;
            quant_q8_cpu(tmp.data(),op.cols,mem.ptr<int8_t>(op.ptr2,op.cols),mem.ptr<float>(op.ptr3,nb));
        }
        return true;
    }
    uint64_t n;
    if (!op.rows || !op.cols || !product(op.rows,op.cols,n)) return fail(why,"qwen4exp: invalid dimensions");
    const uint32_t r=op.rows,c=op.cols;
    if(op.opcode == vm::HcNorm) {
        if ((op.flags & vm::HcFlat) && n > UINT32_MAX) return fail(why,"HcNorm: flat size overflow");
        const float* x=mem.ptr<float>(op.ptr0,n); const float* g=(op.flags&vm::HcFlat)?nullptr:mem.ptr<float>(op.ptr1,n);
        float* y=op.ptr2?mem.ptr<float>(op.ptr2,n):nullptr;
        const uint64_t width=(op.flags&vm::HcFlat)?n:c; const uint64_t count=n/width;
        const bool fq=!(op.flags&vm::HcFlat)&&((op.flags&vm::CanonicalQ8_1)!=0u)&&op.ptr3&&op.ptr4;
        const uint32_t nb=(c+31u)>>5;
        int8_t* q=fq?mem.ptr<int8_t>(op.ptr3,n):nullptr;
        float* sc=fq?mem.ptr<float>(op.ptr4,uint64_t(r)*nb):nullptr;
        std::vector<float> rowtmp(fq?c:0);
        for(uint64_t j=0;j<count;++j) {
            float ss=0; for(uint64_t i=0;i<width;++i) ss=std::fma(x[j*width+i],x[j*width+i],ss);
            float inv=m::rms_inv(ss,static_cast<uint32_t>(width),op.eps);
            for(uint64_t i=0;i<width;++i) { auto z=j*width+i; float v=g?x[z]*inv*g[z]:x[z]*inv; if(y)y[z]=v; if(fq)rowtmp[i]=v; }
            if(fq) quant_q8_cpu(rowtmp.data(),c,q+j*c,sc+j*nb);
        } return true;
    }
    if(op.opcode==vm::HcReduce || op.opcode==vm::HcPost) {
        const bool ind=(op.flags&vm::HcIndependent)!=0, post=op.opcode==vm::HcPost;
        // an independent HcReduce reads only the pre half (mixes / base [hc], scale [0]): the hy_v4 head collapse has
        // exactly that (output_hc_fn [hc], output_hc_base [hc], output_hc_scale [1]); HcPost reads both halves
        float* x=mem.ptr<float>(op.ptr0,n); const float* arg=mem.ptr<float>(op.ptr1,post?c:(ind?uint64_t(r):n));
        float* out=(post||!op.ptr2)?nullptr:mem.ptr<float>(op.ptr2,c); const float* gate=post?mem.ptr<float>(op.ptr2,ind?uint64_t(2)*r:r):arg;
        const float* base=ind?mem.ptr<float>(op.ptr3,post?uint64_t(2)*r:r):nullptr; const float* scale=ind?mem.ptr<float>(op.ptr4,post?2:1):nullptr;
        if(!post) {
            std::vector<float> tmp((!ind&&(op.flags&vm::CanonicalQ8_1)&&op.ptr3&&op.ptr4)?c:0);
            for(uint32_t i=0;i<c;++i){
                float v=ind?m::hc_weighted_sum(x,gate,base,scale,r,c,i,op.eps):m::hc_gated_mean(x,gate,r,c,i);
                if(out)out[i]=v;
                if(!tmp.empty())tmp[i]=v;
            }
            if(!tmp.empty()) quant_q8_cpu(tmp.data(),c,mem.ptr<int8_t>(op.ptr3,c),mem.ptr<float>(op.ptr4,(c+31u)>>5));
        }
        else { float mag; std::memcpy(&mag,&op.aux0,sizeof mag); for(uint64_t i=0;i<n;++i) { uint32_t h=static_cast<uint32_t>(i/c); float w=ind?m::hc_post_weight_independent(gate,base,scale,r,h,mag,op.eps):m::hc_post_weight_gated(gate,r,h); x[i]=std::fma(arg[i%c],w,x[i]); } } return true;
    }
    if(op.opcode==vm::GdnConv || op.opcode==vm::PleConv) {
        const bool ple=op.opcode==vm::PleConv; uint64_t hist;
        if (ple && (!op.aux0 || uint64_t(c-1)*op.aux0 > UINT32_MAX)) return fail(why,"PleConv: invalid dilation");
        uint64_t H=uint64_t(c-1)*(ple?op.aux0:1u);
        if(!product(r,H,hist)) return fail(why,"conv: history overflow");
        const float* x=mem.ptr<float>(op.ptr0,r); const float* w=mem.ptr<float>(op.ptr1,n);
        float* st=H?mem.ptr<float>(op.ptr2,hist):nullptr; const float* gated=ple?mem.ptr<float>(op.ptr3,r):nullptr;
        float* out=mem.ptr<float>(ple?op.ptr4:op.ptr3,r);
        for(uint32_t i=0;i<r;++i) { float* h=H?st+uint64_t(i)*H:nullptr; float v=x[i]; if(ple) { out[i]+=gated[i]+m::silu(m::ple_conv_channel(h,w+uint64_t(i)*c,v,c,op.aux0)); m::ple_conv_shift(h,v,c,op.aux0); } else { out[i]=m::gdn_conv_channel(h,w+uint64_t(i)*c,v,c); m::gdn_conv_shift(h,v,c); } } return true;
    }
    const float* key=mem.ptr<float>(op.ptr0,n); const float* hid=mem.ptr<float>(op.ptr1,n); const float* val=mem.ptr<float>(op.ptr2,c);
    uint64_t nwsize; if(!product(n,2,nwsize)) return fail(why,"PleGate: size overflow");
    const float* nw=mem.ptr<float>(op.ptr3,nwsize); float* out=mem.ptr<float>(op.ptr4,n);
    for(uint32_t h=0;h<r;++h) { uint64_t b=uint64_t(h)*c; float kk=0,qq=0,kq=0;
        for(uint32_t i=0;i<c;++i) { float k=key[b+i],q=hid[b+i]; kk=std::fma(k,k,kk); qq=std::fma(q,q,qq); kq=std::fma(k*nw[b+i],q*nw[n+b+i],kq); }
        float gate=m::ple_gate(kq*m::rms_inv(kk,c,op.eps)*m::rms_inv(qq,c,op.eps),c); for(uint32_t i=0;i<c;++i) out[b+i]=val[i]*gate;
    } return true;
}
}
