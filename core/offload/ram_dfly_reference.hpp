// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_dfly_block.hpp"
#include "ram_engine.hpp"

namespace vegajet::ram::dfly {
// Correctness path only. Never count the reference bridge as BAR0 speed.
// Transport uses KFD's compute-queue memcpy, not the tier's SDMA queues.
// Requires kfd_memcpy_u32 loaded, idle queues and the target's full Q5_K
// dense backend. On any failure coordinator must drain/discard the engine.
template<class Device,class Backend>
class ReferenceTP {
    Device& dev;
    Backend& backend;
    Addresses head{};
    std::array<unsigned,3> rows{};
    const uint8_t* embedding=nullptr;
    static constexpr unsigned vocab=129280,q5=unsigned(GgmlType::Q5_K);
    bool attempted=false,ready=false;
    std::array<SeedFrame,3> seed{};
    std::vector<float> work,other,scores;
    bool submit() {
        if (dev.drain_requested()) return false;
        for (unsigned r=0;r<3;r++) if (!dev.submit_batch(r)) return false;
        for (unsigned r=0;r<3;r++) if (!dev.wait_idle(r)) return false;
        return !dev.drain_requested();
    }
    bool copy_to_all(const Addresses& dst,const std::vector<float>& data) {
        for (unsigned r=0;r<3;r++) if (!dev.upload_to_vram(r,dst[r],data.data(),4*data.size())) return false;
        return true;
    }
    bool embed(unsigned token,const Addresses& dst) {
        other.resize(hidden);
        return ds41_iq1m::GgufShardSet::decode_embedding_row(token,vocab,hidden,q5,embedding,other.data()) && copy_to_all(dst,other);
    }
    bool reduce(const Addresses& src,unsigned m) {
        if (!ready || !submit()) return false;
        work.resize(m*hidden); other.resize(work.size());
        if (!dev.download_from_vram(0,work.data(),src[0],4*work.size())) return false;
        for (unsigned r=1;r<3;r++) {
            if (!dev.download_from_vram(r,other.data(),src[r],4*work.size())) return false;
            for (size_t j=0;j<work.size();j++) work[j]+=other[j];
        }
        return true;
    }
  public:
    static constexpr size_t reserve=sizeof(Scratch)+3*hidden*4;
    ReferenceTP(Device& d,Backend& b):dev(d),backend(b) {}
    // The target image and embedding are borrowed until the final call.
    bool open(const ds41_iq1m::RamImage& image,const Addresses& base,const std::vector<uint8_t>& emb) {
        if (attempted || dev.devices().size()!=3 || dev.drain_requested()) return false;
        attempted=true;
        size_t rb=ggml_row_bytes(q5,hidden);
        if (!rb || emb.size()!=vocab*rb) return false;
        for (auto& d:image.dense) {
            if (d.info.name=="token_embd.weight" && d.info.type==q5 && d.info.full_bytes==emb.size()) embedding=emb.data();
            if (d.info.name!="output.weight") continue;
            if (d.info.type!=q5 || d.info.mode!=ds41_iq1m::DenseSplitMode::RowSplitEven) return false;
            for (unsigned r=0;r<3;r++) {
                rows[r]=vocab/3+(r<vocab%3);
                size_t n=rows[r]*rb;
                if (d.info.card_bytes[r]!=n || image.slab[r]<n || d.offset[r]>image.slab[r]-n || !base[r]) return false;
                head[r]=base[r]+d.offset[r];
            }
        }
        if (!embedding || !head[0]) return false;
        Addresses mask;
        for (unsigned r=0;r<3;r++) {
            auto va=dev.vram_arena(r).alloc(reserve,256);
            if (!va || va%256) return false;
            auto h=va+sizeof(Scratch);
            seed[r]={va,h,h+hidden*4,h+hidden*8}; mask[r]=seed[r].mask;
        }
        ready=embed(128799,mask);
        return ready;
    }
    bool gather(const Addresses& partial) {
        if (!ready || !submit()) return false;
        unsigned start[]={0,1728,3456,5120};
        work.resize(hidden);
        for (unsigned r=0;r<3;r++) if (!dev.download_from_vram(r,work.data()+start[r],partial[r],4*(start[r+1]-start[r]))) return false;
        return copy_to_all(partial,work);
    }
    bool sum(const Addresses& partial,unsigned m) {
        return m==6 && reduce(partial,m) && copy_to_all(partial,work);
    }
    bool predict(const Addresses& residual,const Addresses& h,const Addresses& next,bool more,uint32_t& id) {
        if (!reduce(residual,1) || !dev.download_from_vram(0,other.data(),h[0],4*hidden)) return false;
        for (unsigned i=0;i<hidden;i++) work[i]+=other[i];
        scores.resize(vocab);
        unsigned offset=0;
        for (unsigned r=0;r<3;r++) {
            if (!backend.run_dense_gemv(r,q5,head[r],rows[r],hidden,1,work.data(),false,scores.data()+offset) ||
                !backend.sync_rank(r)) return false;
            offset+=rows[r];
        }
        id=0;
        for (unsigned j=0;j<vocab;j++) {
            if (!std::isfinite(scores[j])) return false;
            if (scores[j]>scores[id]) id=j;
        }
        return !more || embed(id,next);
    }
    bool draft(const Store& store,unsigned pos,unsigned anchor,unsigned depth,const float* previous_final,
               const std::array<Captured,3>& ctx,uint32_t* out) {
        if (!ready || dev.drain_requested() || !previous_final || !depth || depth>5 || !pos || pos>1048576-6 ||
            anchor>=vocab || !out) return false;
        Addresses a;
        for (unsigned r=0;r<3;r++) {
            a[r]=seed[r].anchor;
            if (!dev.upload_to_vram(r,seed[r].hidden_normed,previous_final,4*hidden)) { ready=false; return false; }
        }
        bool ok=embed(anchor,a) && draft_block(dev,store,*this,pos,depth,ctx,seed,out);
        if (!ok) ready=false;
        return ok;
    }
};
} // namespace vegajet::ram::dfly
