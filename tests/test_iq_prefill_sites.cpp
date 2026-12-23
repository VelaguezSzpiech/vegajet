// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_prefill_sites.hpp"
#include <cassert>
#include <cstdio>
using namespace vegajet::ds41_iq1m;
using Sites=PrefillKfd::Sites;
struct Mock {
    alignas(256) unsigned char host[Sites::capacity],vram[6*65536*4],ed[36*5120*4];
    struct {void* host_ptr; uint64_t va,size;} host_stage_{host,uintptr_t(host),sizeof host};
    struct {uint64_t y_f32,ed_f32;} scratch_[1]{{uintptr_t(vram),uintptr_t(ed)}};
    unsigned submissions=0,waits=0,fail=0,upload=0,download=0,grids=0;
    Mock& dev_=*this;
    bool peer_post(){return false;}
    const char* kernel(unsigned,const char* s){return s;}
    bool enqueue_memcpy_async(unsigned r,uint64_t d,uint64_t s,size_t n) {
        assert(!r && n<=sizeof host && (s==uintptr_t(host) || d==uintptr_t(host)));
        (s==uintptr_t(host)?upload:download)+=n;
        std::memcpy(reinterpret_cast<void*>(d),reinterpret_cast<void*>(s),n);return true;
    }
    bool submit_batch(unsigned r){assert(!r);++submissions;return true;}
    bool wait_idle(unsigned r){assert(!r && submissions==++waits);return fail!=2;}
    template<class A> bool enqueue_kernel(unsigned r,char,unsigned gx,unsigned gy,unsigned,unsigned bx,unsigned,unsigned,
                                           const A* a,size_t size,bool ordered) {
        assert(ordered && !r && bx==256 && sizeof(A)==size);
        if constexpr (std::is_same_v<A,vjhcv2::VjDs41HcPreV2Args>) {
            ++grids;
            assert((gx==49*256 || (gx==44*256 && gy==1)) && gy<=8 && a->n==gy && a->flags==1);
            for (unsigned i=0;i<gy;i++) {
                auto* p=reinterpret_cast<float*>(a->x+i*81936);
                assert(p[20479]==p[0] && *reinterpret_cast<float*>(a->pre_in+i*81936)==p[0]+1);
                auto* status=reinterpret_cast<unsigned*>(a->status)+i;
                assert(!*status);
                auto* scratch=reinterpret_cast<unsigned char*>(a->scratch)+i*24576;
                assert(!scratch[0] && !scratch[HcCarry::scratch-1]);
                std::memset(scratch+1,0xba,HcCarry::scratch-2);
                if (fail==1 && i+1==gy) *status=2;
                for (unsigned j=0;j<24;j++) reinterpret_cast<float*>(a->pre+i*96)[j]=p[0]+j;
                std::fill_n(reinterpret_cast<float*>(a->y)+5120*i,5120,p[0]);
            }
        } else {
            assert(gx==a->rows/8*256 && gy==a->m_tokens && a->cols==a->x_stride);
            for (unsigned i=0;i<gy;i++) {
                float* x=reinterpret_cast<float*>(a->x_f32)+i*a->cols;
                assert(x[0]==x[a->cols-1]);
                std::fill_n(reinterpret_cast<float*>(a->y_out)+i*a->y_stride,a->rows,x[0]+a->w_ptr);
            }
        }
        return true;
    }
};
static Mock b;
struct Row {float hc[20480],pre[4],post[4],comb[16],logits[384],qa[1280],query[4128]; HcInputs proj;};
static Row rows[64]; static float x[64][5120];
int main() {
    HcSite sites[64];
    for (unsigned mode:{4u,3u,2u,1u,0u}) for (unsigned variant=0;variant<4;variant++) for (unsigned n:{1u,3u,7u,8u,9u,57u,64u}) {
        bool omit=mode && !(mode%2) && variant;
        std::memset(b.vram,0xa5,sizeof b.vram); b.upload=b.download=0;
        for (unsigned i=0;i<n;i++) {
            auto& t=rows[i]; t.hc[0]=t.hc[20479]=i; t.pre[0]=i+1; x[i][5119]=-1;
            auto& a=sites[i];a={{1,2,3,4},t.hc,t.pre,20,1e-6f,1e-6f,t.pre,t.post,t.comb,x[i]};
            if (variant) {
                a.inputs=&t.proj; auto* w=t.proj.weights;
                w[0]=1;w[1]=variant==1?1+1280*160*34:2;w[2]=variant>=2?3:0;w[3]=variant==3?4:0;
            } else {a.router=42;a.logits=t.logits;}
        }
        unsigned before=b.waits;
        b.grids=0;
        assert(Sites::hc(b,sites,n,mode,omit,mode>=3) && b.waits-before==(n+7)/8);
        assert(b.grids==(mode>=3?(n+7)/8:n));
        unsigned flags=(n+3)/4*16;
        unsigned width=variant?HcInputs::offset(rows[0].proj.count()):384;
        assert(b.upload==n*81936+(mode?std::min(n,8u):n)*24576+flags);
        assert(b.download==n*(96+width*4+(omit?0:20480))+flags);
        for (unsigned i=0;i<n;i++) {
            auto& t=rows[i];
            assert(t.pre[0]==i && t.post[3]==i+7 && t.comb[15]==i+23 && x[i][5119]==(omit?-1.f:float(i)));
            if (!variant) assert(t.logits[383]==i+42);
            else for (unsigned j=0;j<t.proj.count();j++)
                assert(t.proj.data[HcInputs::offset(j+1)-1]==i+(j==1 && variant==1?1:j+1));
        }
    }
    assert(!Sites::hc(b,sites,8,false,false,true));
    ++sites[7].iters;assert(!Sites::hc(b,sites,8,true,false,true));--sites[7].iters;
    for (auto fault:{1u,2u}) for (bool tile:{false,true}) {
        b.fail=fault;for (unsigned j=0;j<8;j++) rows[j].pre[0]=j+1;
        assert(!Sites::hc(b,sites,8,tile,false,tile));
    }
    b.fail=0;float freq[32];for (unsigned j=0;j<32;j++) freq[j]=.02f/(j+1);
    for (unsigned ratio:{1u,2u}) for (unsigned pos:{0u,509u,512u,1024u,1048512u}) {
        unsigned count=0,before=b.waits;
        for (unsigned i=0;i<64;i++) {
            rows[i].qa[0]=rows[i].qa[1279]=i+123;rows[i].query[0]=-1000;
        }
        assert(Sites::queries(b,rows,x[0],pos,64,ratio,5,7,freq));
        for (unsigned i=0;i<64;i++) {
            auto* q=rows[i].query;
            if ((pos+i+1)/ratio<=512) {assert(q[0]==-1000);continue;}
            count++;float ref[4096],raw[4096];std::fill_n(raw,4096,i+128.f);
            transform_query(raw,ref,pos+i,freq);
            assert(!std::memcmp(q,ref,sizeof ref) && q[4096]==i+7 && q[4127]==i+7);
        }
        assert(b.waits-before==(count+31)/32);
    }
    puts("PASS tagged HC rows, split/paired inputs, router, failed status/drain and query suffix");
}
