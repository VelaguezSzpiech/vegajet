// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_prefill_index.hpp"
#include <cassert>
#include <cstdio>
#include <numeric>
#include <type_traits>
using namespace vegajet::ds41_iq1m;
namespace {
using I=PrefillKfd::Index;
struct Mock {
    IndexState index_{};
    bool radix_=true;
    alignas(256) uint8_t score[5*1048576],stage[327680],ed[737280];
    uint64_t scores_=uintptr_t(score);
    struct {uint64_t ed_f32;} scratch_[1]{{uintptr_t(ed)}};
    struct {uint64_t x_off;} hstage_[1]{};
    struct {void* host_ptr; uint64_t va;} host_stage_{stage,uintptr_t(stage)};
    Mock& dev_=*this;
    unsigned l=0,row=0,gather=0,appends=0,submits=0,fail=0;
    bool publish_keys(unsigned layer,unsigned first,unsigned count,const uint8_t* src) {
        assert(l==layer && index_.address(layer,first,count) && src[0]==l);
        index_.published(l,first+count); ++appends;return true;
    }
    bool select_keys(unsigned layer,unsigned n,const float* q,const float* w,int32_t* ids) {
        assert(layer==l && l<=20 && n>=32768 && index_.plane[IndexState::source(l)].written==n);
        assert(q[0]==w[0]);
        std::memset(score,0x55,4*n);
        if (layer==20) {
            std::iota(index_.blocks,index_.blocks+2047,unsigned(q[0]));
            index_.blocks[2047]=(n-1)/8;index_.blocks[2048]=2048;
            index_.mask_n=n;
        }
        std::iota(ids,ids+512,0);
        return true;
    }
    bool enqueue_memcpy_async(unsigned r,uint64_t dst,uint64_t src,unsigned n) {
        assert(!r && n<=sizeof(stage));
        std::memcpy(reinterpret_cast<void*>(dst),reinterpret_cast<void*>(src),n); return true;
    }
    const char* kernel(unsigned,const char* name){return name;}
    bool submit_batch(unsigned) {return ++submits!=fail;}
    bool wait_idle(unsigned) {return true;}
    template<class T> bool enqueue_kernel(unsigned r,char,unsigned gx,unsigned,unsigned,unsigned,unsigned,unsigned,
                                          const T* a,size_t size,bool ordered) {
        assert(!r && ordered);
        if constexpr (std::is_same_v<T,IndexState::Score>) {
            row=unsigned(*reinterpret_cast<const float*>(a->q));
            auto v=reinterpret_cast<const float*>(a->weights);
            assert(v[0]==row && v[1]==l && unsigned(v[2])<=index_.plane[IndexState::source(l)].written);
            assert(size==(a->n>=8192?36:44) && gx==256*(size==36?(a->n+31)/32:a->n));
            if (gather) {
                assert(a->key==scores_+IndexState::packed_offset && a->n==index_.packed_rows(unsigned(v[2])));
                assert(gather==row+1);
            } else assert(a->n==v[2] && a->key==index_.plane[IndexState::source(l)].va);
            std::memset(score,0x33,a->n*4);
        } else if constexpr (std::is_same_v<T,IndexState::Select>) {
            auto* mask=reinterpret_cast<uint8_t*>(a->mask);
            assert(a->flags==(gather || l<20?0u:l==20?1u:2u));
            if (a->flags==1) std::memset(mask,row+1,a->n);
            if (a->flags==2) for (unsigned j=0;j<a->n;j++) assert(mask[j]==row+1);
            auto* ids=reinterpret_cast<int32_t*>(a->sel);
            std::iota(ids,ids+512,0);
            gather=0;
        } else {
            auto* list=reinterpret_cast<uint32_t*>(a->list);
            assert(size==28 && gx==2048*256 && a->rows>=32768 && l>20 && list[2048]==2048);
            assert(list[2047]==(a->rows-1)/8 && a->out==scores_+IndexState::packed_offset);
            gather=list[0]+1;
            std::memset(reinterpret_cast<void*>(a->out),0xff,16384*68);
        }
        return true;
    }
};
void test(unsigned pos,unsigned n,bool fail=false) {
    static Mock b;
    b.index_.compact=true; b.appends=b.submits=0; b.fail=fail?1:0;
    for (unsigned i=0;i<4;i++) b.index_.plane[i]={uint64_t(i+1)<<32,pos/(i==3?1u:2u)};
    I index;
    assert(!index.begin(b,pos,n,pos+n-1) && index.begin(b,pos,n,pos+n) && !index.finish(b));
    float q[64][4096]{},w[64][32]{}; int32_t ids[64][512]; I::Query rows[64];
    unsigned appends=0;
    for (unsigned l:I::layers) {
        b.l=l;
        unsigned ratio=l<20?2:1, fresh=l>20?0:(pos+n)/ratio-pos/ratio;
        uint8_t keys[64*68]={uint8_t(l)};
        if (fresh) ++appends;
        for (unsigned i=0;i<n;i++) {
            q[i][0]=w[i][0]=float(i); w[i][1]=float(l); w[i][2]=float((pos+i+1)/ratio);
            rows[i]={q[i],w[i],ids[i]};
        }
        assert(!index.select(b,l,keys,fresh+1,rows));
        if (!index.select(b,l,fresh?keys:nullptr,fresh,rows)) {
            assert(fail && b.submits==1 && !index.finish(b));
            assert(!index.select(b,l,fresh?keys:nullptr,fresh,rows));
            return;
        }
        for (unsigned i=0;i<n;i++) for (unsigned j=0;j<512;j++) {
            unsigned visible=(pos+i+1)/ratio;
            int expected=j<visible?int(j+(l>20 && visible>=32768?8*i:0)):-1;
            assert(ids[i][j]==expected);
        }
    }
    assert(!fail && b.appends==appends && index.finish(b) && !index.finish(b));
}
}
int main() {
    for (unsigned pos:{0u,1u,501u,1001u,8177u,16369u,32735u,65511u,524256u,1048512u})
        for (unsigned n:{1u,2u,7u,8u,9u,63u,64u}) test(pos,n);
    test(16384,64,true);
    std::puts("PASS grouped index publications, per-query masks, causal lists and remaps across boundaries");
}
