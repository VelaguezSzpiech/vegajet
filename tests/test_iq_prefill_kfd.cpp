// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_prefill_kfd.hpp"
#include <cassert>
#include <cstdio>
#include <functional>
#include <type_traits>
#include <vector>
using namespace vegajet::ds41_iq1m;
namespace {
using P=PrefillChain;
struct Mock {
    struct Rank {
        alignas(256) uint8_t ed[36*5120*4],y[6*65536*4],ring[CsaFrame::ring_total],plane[4][1024*288];
        std::vector<std::function<void()>> queue;
    } rank[3];
    alignas(256) uint8_t stage[3][327680];
    struct {void* host_ptr; uint64_t va;} host_stage_{stage,uintptr_t(stage)};
    struct {uint64_t x_off;} hstage_[3]{};
    struct {uint64_t y_f32,ed_f32;} scratch_[3]{};
    struct {bool push=false;} flow_;
    bool chained_=true,fp32_act_ref_=true,split_csa_=true;
    unsigned ready_mask_=0,sent=0,waited=0,fail_rank=3;
    uint64_t kv_cursor_=0,rings_[3],kv_[3][4];
    Mock& dev_=*this;
    Mock() {
        for (unsigned r=0;r<3;r++) {
            rings_[r]=uintptr_t(rank[r].ring);
            for (unsigned i=0;i<4;i++) kv_[r][i]=uintptr_t(rank[r].plane[i]);
            hstage_[r]={r*sizeof(stage[r])};
            scratch_[r]={uintptr_t(rank[r].y),uintptr_t(rank[r].ed)};
        }
    }
    const char* kernel(unsigned,const char* name) {return name;}
    bool enqueue_memcpy_async(unsigned r,uint64_t d,uint64_t s,unsigned n) {
        rank[r].queue.emplace_back([=]{std::memcpy(reinterpret_cast<void*>(d),reinterpret_cast<void*>(s),n);});
        return true;
    }
    template<class T> bool enqueue_kernel(unsigned r,char,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,
                                          const T* arg,size_t size,bool ordered) {
        assert(size==sizeof(T) && ordered);
        rank[r].queue.emplace_back([a=*arg,r]{
            if constexpr (std::is_same_v<T,P::Dense>) {
                for (unsigned j=0;j<a.m_tokens;j++) {
                    const float* src=reinterpret_cast<float*>(a.x_f32)+j*a.x_stride;
                    float* dst=reinterpret_cast<float*>(a.y_out)+j*a.y_stride;
                    dst[0]=src[0]+1;
                }
            } else if constexpr (std::is_same_v<T,P::Mla>) {
                auto pos=unsigned(*reinterpret_cast<float*>(a.qh))-1;
                assert(a.heads==(r==1?16:24));
                assert(a.pos==std::min(pos,127u));
                for (unsigned t=127-a.pos;t<128;t++) {
                    auto* row=reinterpret_cast<unsigned*>(a.win+528*((a.pos+1+t)%128));
                    assert(row[0]==pos+t-127);
                }
                if (a.cmp_visible) assert(*reinterpret_cast<unsigned*>(a.cmp+288*(a.cmp_visible-1))==a.cmp_visible);
                *reinterpret_cast<float*>(a.oq)=float(pos+1);
            } else {
                for (unsigned j=0;j<a.n;j++) assert(*reinterpret_cast<float*>(a.x[j])==a.pos[j]+1);
            }
        });
        return true;
    }
    bool submit_batch(unsigned r) {
        assert(sent==r && !waited);
        if (r==fail_rank) return false;
        ++sent;
        return true;
    }
    bool wait_idle(unsigned r) {
        assert(sent==fail_rank && r==waited);
        for (auto& f:rank[r].queue) f();
        rank[r].queue.clear();
        if (++waited==sent) sent=waited=0;
        return true;
    }
};
struct Walk {
    Mock b;
    PrefillKfd tx;
    CsaFrame frames[64];
    float q[64][1280]{},sink[24]{},freq[32]{},out[64][3][5120]{};
    unsigned window[128][132]{},cmp[64][72]{};
    bool run(unsigned start,unsigned count) {
        assert(!tx.begin(b,start,count,start+count-1));
        assert(tx.begin(b,start,count,start+count) && !tx.finish(b));
        for (unsigned l=0;l<40;l++) {
            for (unsigned i=0;i<count;i++) {
                auto& f=frames[i];
                f={}; f.layer=l; f.pos=start+i;
                window[f.pos%128][0]=f.pos; f.window=reinterpret_cast<uint8_t*>(window);
                q[i][0]=float(f.pos); f.inv_freq=freq;
                for (unsigned r=0;r<3;r++) {
                    f.rank[r]={r==1?16u:24u,q[i],sink,out[i][r]};
                    f.weight[r]={16,32,48};
                }
                if (f.ratio()) {
                    f.visible=(f.pos+1)/f.ratio(); f.selected=std::min(512u,f.visible);
                    for (unsigned j=0;j<f.selected;j++) f.indices[j]=j;
                    if (f.source()==l && !((f.pos+1)%f.ratio())) {
                        cmp[i][0]=f.visible; f.emitted=reinterpret_cast<uint8_t*>(cmp[i]);
                    }
                }
            }
            unsigned consumed=0;
            for (unsigned i=0;i<count;i++) for (auto& rank:out[i]) rank[0]=-1;
            auto consume=[&](unsigned i) noexcept {
                assert(i==consumed++ && !b.waited);
                assert(b.sent==((i/P::limit==(count-1)/P::limit)?0:3));
                for (auto& rank:out[i]) assert(rank[0]==start+i+3);
            };
            PrefillKfd::Posts posts(consume);
            if (!tx.attention(b,frames,count,&posts)) {assert(!consumed);return false;}
            posts.consume(); posts.consume();
            assert(consumed==count);
        }
        return tx.finish(b) && b.kv_cursor_==uint64_t(start+count)*40;
    }
};
}
int main() {
    static Walk w;
    unsigned pos=0;
    for (unsigned n:{1u,6u,9u,63u,64u,64u,64u,64u,64u,64u,64u,5u}) {
        assert(w.run(pos,n)); pos+=n;
    }
    w.b.fail_rank=2;
    assert(!w.run(pos,8) && !w.b.sent && !w.b.waited && !w.tx.finish(w.b) && w.b.kv_cursor_==UINT64_MAX);
    std::puts("PASS TP3 prefill, staged queue execution through 512 picks and partial submit failure");
}
