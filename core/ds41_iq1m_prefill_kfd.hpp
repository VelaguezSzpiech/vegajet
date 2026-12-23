// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ds41_iq1m_prefill_chain.hpp"
#include "ds41_iq1m_index.hpp"
#include <vector>

namespace vegajet::ds41_iq1m {
// Exclusive layer-major transaction, entered and left at a drained decode
// boundary. The owner must reserve to end before producing the frames and
// keep their Q, weights, host rings and compressed planes live until return.
// A failed transaction invalidates the sequence, never retry staged packets.
struct PrefillKfd {
    struct Sites;
    struct Index;
    struct Ffn;
    // Non-owning, host-only. A bit becomes runnable only after all three
    // partials are detached from staging. No callbacks during a failed drain.
    struct Posts {
        template<class F> explicit Posts(F& fn):context(&fn),apply([](void* ctx,unsigned row) noexcept {
            static_assert(noexcept(fn(row)),"A pending queue cannot unwind");
            (*static_cast<F*>(ctx))(row);
        }) {}
        void ready(unsigned row) noexcept { rows|=uint64_t(1)<<row; }
        void consume() noexcept {
            while (rows) {
                apply(context,__builtin_ctzll(rows));
                rows&=rows-1;
            }
        }
      private:
        void* context;
        void (*apply)(void*,unsigned) noexcept;
        uint64_t rows=0;
    };
    // Diagnostic only. Call after complete sequence drain. The unused
    // suffix of a fresh ring and unreserved plane tails are not readable.
    template<class Backend>
    static bool matches(Backend& b,unsigned l,const uint8_t* window,unsigned window_rows,
                        const uint8_t* kv,const uint8_t* keys,unsigned n) {
        if (l>=40 || !window || window_rows>128 || n>1048576) return false;
        auto i=IndexState::source(l);
        if (n && (!kv || !keys || i<0 || l>20 || b.index_.plane[i].written!=n)) return false;
        std::vector<uint8_t> read(65536);
        for (unsigned r=0;r<3;r++) {
            auto check=[&](uint64_t va,const uint8_t* src,size_t size) {
                for (size_t j=0;j<size;j+=read.size()) {
                    size_t m=std::min(read.size(),size-j);
                    if (!b.dev_.download_from_vram(r,read.data(),va+j,m) || std::memcmp(read.data(),src+j,m))
                        return false;
                }
                return true;
            };
            if (!check(b.rings_[r]+l*CsaFrame::ring_bytes,window,window_rows*528)) return false;
            if (n && (!check(b.kv_[r][i],kv,n*288) ||
                      !check(r?b.index_.peers[r-1][i]:b.index_.plane[i].va,keys,n*68))) return false;
        }
        return true;
    }
    PrefillKfd()=default;
    PrefillKfd(const PrefillKfd&)=delete;
    PrefillKfd& operator=(const PrefillKfd&)=delete;

    template<class Backend>
    bool begin(Backend& b,unsigned pos,unsigned rows,unsigned reserved_end) {
        if (owner || !rows || rows>PrefillWindow::capacity || pos>=reserved_end ||
            reserved_end>1048576 || rows>reserved_end-pos || !b.chained_ || !b.fp32_act_ref_ ||
            b.kv_cursor_!=uint64_t(pos)*40 || b.flow_.push || b.ready_mask_ || !b.host_stage_.host_ptr)
            return false;
        for (unsigned r=0;r<3;r++) if (!b.rings_[r] || !b.kernel(r,"vj_ds41_rope_tail_multi")) return false;
        owner=&b; start=pos; count=rows; reserved=reserved_end;
        // While active, a stray M1 attention call cannot pass ordered().
        b.kv_cursor_=UINT64_MAX;
        return true;
    }

    // Includes both dense projections around attention. No intermediate
    // results leave the cards. One rank-local partial vector per input.
    template<class Backend>
    bool attention(Backend& b,const CsaFrame* frames,unsigned n,Posts* posts=nullptr) {
        if (owner!=&b || failed || !frames || n!=count || layer>=40 || b.kv_cursor_!=UINT64_MAX) return false;
        failed=true;
        for (unsigned i=0;i<n;i++) {
            auto& f=frames[i];
            if (!f.ordered(uint64_t(start+i)*40+layer) || !f.window || !f.inv_freq) return false;
        }
        PrefillWindow windows[3];
        for (unsigned first=0;first<n;first+=PrefillChain::limit) {
            const unsigned m=std::min(n-first,PrefillChain::limit);
            PrefillChain chains[3]{};
            // Enqueue on each rank before ringing any doorbell. The first
            // microtile publishes the entire layer's append run. The window
            // scratch remains live through all subsequent microtiles.
            for (unsigned r=0;r<3;r++) {
                auto& sc=b.scratch_[r];
                auto offset=b.hstage_[r].x_off;
                auto* host=static_cast<uint8_t*>(b.host_stage_.host_ptr)+offset;
                auto stage=b.host_stage_.va+offset;
                unsigned src=frames->source();
                auto plane=src?b.kv_[r][IndexState::source(src)]:b.rings_[r];
                CsaFrame::Resident live{b.rings_[r],plane};
                auto copy=[&](uint64_t dst,uint64_t from,unsigned bytes) {
                    return b.enqueue_memcpy_async(r,dst,from,bytes);
                };
                if (!first) {
                    unsigned cm=n*528,at=cm;
                    for (unsigned i=0;i<n;i++) {
                        auto& f=frames[i];
                        std::memcpy(host+i*528,f.window+(f.pos%128)*528,528);
                        if (f.emitted) { std::memcpy(host+at,f.emitted,288); at+=288; }
                    }
                    if (!windows[r].begin(layer,start,n,reserved,live.ring+layer*CsaFrame::ring_bytes,
                        sc.ed_f32+PrefillChain::window_offset,stage,plane,at==cm?0:stage+cm,copy)) return false;
                }
                auto launch=[&](const char* name,unsigned gx,unsigned gy,const auto& args) {
                    auto* k=b.kernel(r,name);
                    return k && b.dev_.enqueue_kernel(r,*k,gx,gy,1,256,1,1,&args,sizeof(args),true);
                };
                if (!chains[r].pack(frames+first,m,r,live,windows[r],host,stage,sc.ed_f32,sc.y_f32,b.split_csa_) ||
                    !chains[r].enqueue(copy,launch) || (first+m==n && !windows[r].commit(copy))) return false;
            }
            __atomic_thread_fence(__ATOMIC_RELEASE);
            unsigned sent=0;
            while (sent<3 && b.dev_.submit_batch(sent)) sent++;
            bool ok=sent==3;
            if (ok && posts) posts->consume();
            for (unsigned r=0;r<sent;r++) ok=b.dev_.wait_idle(r) && ok;
            if (!ok) return false;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            for (auto& chain:chains) if (!chain.unpack()) return false;
            if (posts) for (unsigned i=first;i<first+m;i++) posts->ready(i);
        }
        ++layer;
        failed=false;
        return true;
    }
    template<class Backend> bool finish(Backend& b) {
        if (owner!=&b || failed || layer!=40 || b.kv_cursor_!=UINT64_MAX) return false;
        b.kv_cursor_=uint64_t(start+count)*40;
        owner=nullptr; layer=0;
        return true;
    }
  private:
    const void* owner=nullptr;
    unsigned start=0,count=0,reserved=0,layer=0;
    bool failed=false;
};
} // namespace vegajet::ds41_iq1m
