// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ds41_iq1m_prefill.hpp"
#include <cstdlib>

namespace vegajet::ds41_iq1m {
// Eight consecutive queries of one layer on one rank. Queue barriers reuse
// the same planes scratch across CSA dispatches, never the counter words.
struct PrefillChain {
    using Mla=vjds41spec::MlaLatentArgs;
    using Multi=vjds41spec::RopeMultiArgs;
    using Dense=CsaFrame::Dense;
    static constexpr unsigned limit=8, result=5120*4, stride=CsaFrame::header+1280*4;
    static constexpr unsigned output_bytes=limit*result, status_stride=24*4;
    static constexpr unsigned prefix=CsaFrame::counters+limit*status_stride;
    static constexpr unsigned q_offset=output_bytes+prefix+limit*stride;
    static constexpr unsigned ctx_offset=q_offset+limit*24*2048;
    static constexpr unsigned window_offset=65536;
    static constexpr unsigned stage_offset=64*(528+288);
    static_assert(ctx_offset+limit*24*2048<=6*65536*4);
    static_assert(window_offset+PrefillWindow::bytes<=CsaFrame::planes);
    static_assert(prefix+limit*stride<=65536 && prefix+limit*stride+816<output_bytes);
    static_assert(stage_offset+output_bytes+limit*status_stride<=65536*4);
    static_assert(vjds41spec::kRopeMultiMax>=4);

    Mla args[limit]{};
    Multi forward[2]{},inverse[2]{};
    Dense qb{},oa{},ob{};
    unsigned n=0,heads=0,grid[limit]{};
    uint64_t stage=0,y=0;
    uint8_t* host=nullptr;
    float* dest[limit]{};

    // GTT input and return ranges intentionally overlap. No readback until
    // the whole group's completion; consume the input in the first dispatch.
    bool pack(const CsaFrame* f,unsigned m,unsigned rank,CsaFrame::Resident live,
              PrefillWindow& tile,uint8_t* cpu,uint64_t gtt,uint64_t ed,uint64_t buffer,bool planes) {
        if (n || !f || !m || m>limit || rank>=3 || !cpu || !gtt || !ed || !buffer) return false;
        y=buffer; stage=gtt+stage_offset; host=cpu+stage_offset;
        std::memset(host,0,prefix);
        heads=rank==1?16:24;
        for (unsigned i=0;i<m;i++) {
            auto& a=args[i]; auto& row=f[i];
            if (!row.inv_freq || row.rank[rank].heads!=heads) return false;
            const unsigned at=prefix+i*stride;
            const uint64_t va=y+output_bytes+at;
            // pack() appends window and latent beyond stride. They are
            // already in the tile stage, not part of this group's upload.
            if (!row.pack(rank,host+at,stride+816,va,y+i*result,a,&live)) return false;
            CsaFrame::Chain c{};
            if (!row.bind(rank,a,y+q_offset+i*heads*2048,y+ctx_offset+i*heads*2048,c) ||
                !tile.bind(row,c,a)) return false;
            if (i && (qb.w_ptr!=c.qb.w_ptr || oa.w_ptr!=c.oa.w_ptr || ob.w_ptr!=c.ob.w_ptr)) return false;
            if (!i) {
                qb=c.qb; oa=c.oa; ob=c.ob;
                qb.m_tokens=oa.m_tokens=ob.m_tokens=m;
                qb.x_stride=stride/4;
                // O_A writes at the beginning of each consumed Q row.
                oa.y_stride=ob.x_stride=heads*512;
            }
            // Rotation tables are already bound to the corresponding
            // absolute query. Counter banks live 2304 B above each status.
            a.status=y+output_bytes+i*status_stride;
            grid[i]=planes && row.selected>=128 ? CsaFrame::split_grid(a,ed) : heads*256;
            auto append=[](Multi& out,const CsaFrame::Rope& src) {
                unsigned j=out.n++;
                out.x[j]=src.x; out.table[j]=src.freq; out.rows[j]=src.rows;
                out.dim[j]=src.dim; out.pos[j]=src.pos; out.sign[j]=src.sign;
            };
            append(forward[i/4],c.forward); append(inverse[i/4],c.inverse);
            dest[i]=row.rank[rank].out;
        }
        n=m;
        return true;
    }
    static bool q5x4_enabled() {
        static const bool enabled=[] {
            const char* mode=std::getenv("VJ_IQ_PREFILL_Q5X4");
            return mode && !std::strcmp(mode,"1");
        }();
        return enabled;
    }
    template<class Copy,class Launch> bool enqueue(Copy copy,Launch launch) const {
        auto dense=[&](const Dense& d) {
            if (!(n%4) && q5x4_enabled()) {
                if (d.add_to_out || !d.n_groups || d.cols%256 || d.rows%8 || d.m_tokens!=n) return false;
                return launch("vj_ds41_iq1m_prefill_q5x4",d.rows/8*256,d.n_groups*(n/4),d);
            }
            return launch("vj_ds41_iq1m_dense_q5k_f32",d.rows/8*256,d.n_groups*n,d);
        };
        auto rotate=[&](const Multi* a) {
            for (unsigned i=0;i<(n+3)/4;i++)
                if (!launch("vj_ds41_rope_tail_multi",a[i].n*heads*32,1u,a[i])) return false;
            return true;
        };
        if (!n || !copy(y+output_bytes,stage,prefix+n*stride) || !dense(qb) || !rotate(forward)) return false;
        for (unsigned i=0;i<n;i++) if (!launch("vj_ds41_iq1m_csa_f32",grid[i],1u,args[i])) return false;
        if (!rotate(inverse) || !dense(oa) || !dense(ob)) return false;
        // A full group's statuses directly follow its last output. For
        // tails copy them separately rather than returning stale rows.
        const unsigned bytes=n*result+(n==limit ? limit*status_stride : 0);
        for (unsigned i=0;i<bytes;i+=65536)
            if (!copy(stage+i,y+i,std::min(65536u,bytes-i))) return false;
        return n==limit || copy(stage+n*result,y+output_bytes,n*status_stride);
    }
    bool unpack() const {
        if (!n) return false;
        for (unsigned i=0;i<n;i++) {
            uint32_t status;
            std::memcpy(&status,host+n*result+i*status_stride,4);
            if (status) return false;
        }
        for (unsigned i=0;i<n;i++) std::memcpy(dest[i],host+i*result,result);
        return true;
    }
};
} // namespace vegajet::ds41_iq1m
