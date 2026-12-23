// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ds41_iq1m_prefill_kfd.hpp"
#include <vector>

namespace vegajet::ds41_iq1m {
// Single layer-major tile. The key planes may physically include future
// rows. Each query always receives its own causal prefix and L20 mask.
struct PrefillKfd::Index {
    struct Query { const float* q; const float* weights; int32_t* ids; };
    static constexpr unsigned layers[]={2,8,14,20,24,28,32,36};
    Index()=default;
    Index(const Index&)=delete;
    Index& operator=(const Index&)=delete;
    template<class Backend>
    bool begin(Backend& b,unsigned pos,unsigned rows,unsigned reserved_end) {
        if (owner || !rows || rows>64 || pos>=reserved_end || reserved_end>IndexState::limit ||
            rows>reserved_end-pos || !b.radix_ || !b.index_.compact || !b.scores_) return false;
        for (unsigned j=0;j<4;j++) if (b.index_.plane[j].written!=pos/(j==3?1:2)) return false;
        owner=&b; start=pos; count=rows;
        if (pos+rows>=IndexState::pack_min) lists.resize(rows);
        b.index_.mask_n=0;
        return true;
    }
    // keys: first *new* 68-byte key. Supply exactly floor(end/r)-floor(start/r)
    // contiguous rows on each source, none on consumers. No blind truncation.
    template<class Backend>
    bool select(Backend& b,unsigned layer,const uint8_t* keys,unsigned appended,const Query* q) {
        if (&b!=owner || failed || cursor>=8 || layers[cursor]!=layer || !q) return false;
        const unsigned ratio=layer<20?2:1, first=start/ratio, end=(start+count)/ratio;
        auto& plane=b.index_.plane[IndexState::source(layer)];
        if (appended!=(layer<=20?end-first:0) || bool(appended)!=bool(keys) ||
            plane.written!=(layer<=20?first:end)) return false;
        for (unsigned i=0;i<count;i++) if (!q[i].ids ||
            ((start+i+1)/ratio>512 && (!q[i].q || !q[i].weights))) return false;
        failed=true;
        if (appended && !b.publish_keys(layer,first,appended,keys)) return false;
        if (plane.written!=end) return false;
        for (unsigned i=0;i<count;) {
            unsigned visible=(start+i+1)/ratio;
            if (visible<=512) {
                for (unsigned j=0;j<512;j++) q[i].ids[j]=j<visible?int32_t(j):-1;
                i++;
            } else if (layer<=20 && visible>=IndexState::pack_min) {
                // Reuse the exact distributed M1 path. Narrow the logical
                // frontier only during this synchronous call, never on disk.
                plane.written=visible;
                if (!b.select_keys(layer,visible,q[i].q,q[i].weights,q[i].ids)) return false;
                plane.written=end;
                if (layer==20) {
                    if (!b.index_.list_valid(visible)) return false;
                    std::copy_n(b.index_.blocks,IndexState::list_words,lists[i].data());
                    b.index_.mask_n=0;
                }
                i++;
            } else {
                unsigned m=1;
                while (m<8 && i+m<count && ((start+i+m+1)/ratio>=IndexState::pack_min)==
                                              (visible>=IndexState::pack_min)) ++m;
                if (!group(b,layer,q,i,m,ratio,visible>=IndexState::pack_min)) return false;
                i+=m;
            }
        }
        ++cursor; failed=false;
        return true;
    }
    template<class Backend> bool finish(Backend& b) {
        if (&b!=owner || failed || cursor!=8) return false;
        b.index_.mask_n=0;
        cursor=0; owner=nullptr; return true;
    }
  private:
    const void* owner=nullptr;
    unsigned start=0,count=0,cursor=0;
    bool failed=false;
    using List=std::array<uint32_t,IndexState::list_words>;
    std::vector<List> lists;
    template<class Backend>
    bool group(Backend& b,unsigned layer,const Query* q,unsigned first,unsigned m,unsigned ratio,bool compact) {
        constexpr unsigned query_bytes=16512, mask_pitch=32768, masks=2*1024*1024;
        static_assert(masks+64*mask_pitch==4*IndexState::limit);
        static_assert(IndexState::packed_offset+16384*68<=masks);
        static_assert(4*(IndexState::pack_min+64)<masks);
        // Scores occupy the mask bank only on tiles with no short L20
        // queries. Long queries crossing 32768 cannot reach it. Consumer
        // gathers write below the bank and score at most 16384 packed rows.
        const unsigned pitch=compact?query_bytes+8208:query_bytes;
        static_assert(8*(query_bytes+8208+2048)<=262144);
        auto& s=b.index_;
        const uint64_t keys=s.plane[IndexState::source(layer)].va;
        auto ed=b.scratch_[0].ed_f32, offset=b.hstage_[0].x_off;
        uint64_t stage=b.host_stage_.va+offset,output=ed+pitch*m;
        auto* host=static_cast<uint8_t*>(b.host_stage_.host_ptr)+offset;
        for (unsigned j=0;j<m;j++) {
            auto* p=host+j*pitch;
            std::memcpy(p,q[first+j].q,16384);
            std::memcpy(p+16384,q[first+j].weights,128);
            if (compact) std::memcpy(p+query_bytes,lists[first+j].data(),sizeof(List));
        }
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (!b.enqueue_memcpy_async(0,ed,stage,m*pitch)) return false;
        auto launch=[&](const char* name,unsigned grid,const auto& args,unsigned size) {
            auto* k=b.kernel(0,name);
            return k && b.dev_.enqueue_kernel(0,*k,grid,1,1,256,1,1,&args,size,true);
        };
        for (unsigned j=0;j<m;j++) {
            unsigned row=first+j,n=(start+row+1)/ratio;
            uint64_t input=ed+j*pitch;
            uint64_t key=keys;
            if (compact) {
                key=b.scores_+IndexState::packed_offset;
                struct Gather {uint64_t keys,list,out;uint32_t rows;} g{keys,input+query_bytes,key,n};
                if (!launch("vj_ds41_iq1m_gather",2048*256,g,28)) return false;
                n=s.packed_rows(n);
            }
            const bool wave=n>=8192;
            IndexState::Score a{input,key,input+16384,b.scores_,n,32,128};
            IndexState::Select d{a.score,output+j*2048,b.scores_+masks+row*mask_pitch,n,
                                  compact || layer<20?0u:layer==20?1u:2u,8,2048};
            if (!launch(wave?"vj_ds41_iq1m_wave_score":"vj_ds41_idx_score_mx4",
                        256*(wave?(n+31)/32:n),a,wave?36:44) ||
                !launch("vj_ds41_idx_select",256,d,sizeof(d))) return false;
        }
        if (!b.enqueue_memcpy_async(0,stage,output,2048*m) || !b.dev_.submit_batch(0) ||
            !b.dev_.wait_idle(0)) return false;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        for (unsigned j=0;j<m;j++) {
            unsigned row=first+j,n=(start+row+1)/ratio;
            auto* ids=q[row].ids;
            std::memcpy(ids,host+2048*j,2048);
            if (compact) {
                std::copy_n(lists[row].data(),IndexState::list_words,s.blocks);
                s.mask_n=n;
                bool ok=s.remap(ids,n);
                s.mask_n=0;
                if (!ok) return false;
            } else if (!IndexState::valid(ids,n)) return false;
        }
        return true;
    }
};
} // namespace vegajet::ds41_iq1m
