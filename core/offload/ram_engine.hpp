// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_iq1m_loader.hpp"
#include "ram_session.hpp"
#include "ram_kv_tail.hpp"
#include "ram_routes.hpp"
#include <algorithm>
#include <filesystem>
#include <cstring>

namespace vegajet::ds41_iq1m {
using Sizes=ram::LoadPlan::Sizes;
// Full-context ownership stays with the decoder. Only these eight linear
// planes may be lent. Scratch includes window, code, BAR, draft and all other
// allocations outside this image. Offsets are relative to one slab per rank.
struct RamImage {
    static constexpr size_t limit=(302ull<<30)/10, ordinary=36;
    struct Plane { size_t offset,bytes,stride,ratio,source; };
    struct Dense {
        DenseTensorAudit info;
        Sizes offset{};
        std::array<DenseSlice,3> slice{};
        std::vector<float> host_f32{}; // M1 runtime norms, HC, sinks, bias
    };
    ram::LoadPlan plan;
    Sizes slab{},hot{},slot{},external{};
    std::array<std::vector<Plane>,3> planes;
    std::vector<Dense> dense;
    std::vector<uint8_t> permanent;
    std::vector<ExpertBlobLayout> layout; // [(layer*384+expert)*3+rank]
    size_t cpu=0;

    template<class Reader>
    bool build(const Reader& g,const char* placement,Sizes reserve) {
        RamImage next;
        if (!next.describe(g,placement,reserve)) return false;
        *this=std::move(next);
        return true;
    }
    bool bind(const Sizes& base,Sizes& resident,std::vector<ram::Slot>& slots,bool lend=true) const {
        if (plan.blobs.empty() || !slots.empty()) return false;
        for (unsigned r=0;r<3;r++) {
            if (!base[r] || base[r]%4096 || slab[r]>UINTPTR_MAX-base[r]) return false;
            resident[r]=base[r]+hot[r];
            for (size_t i=0;i<ordinary;i++) slots.push_back({r,reinterpret_cast<void*>(base[r]+slot[r]+i*plan.slot[r]),plan.slot[r]});
            if (lend) for (auto p:planes[r]) {
                ram::KvTail tail({r,reinterpret_cast<void*>(base[r]+p.offset),p.bytes},p.stride,p.ratio,0);
                ram::Result rc;
                do rc=tail.append(slots,plan.slot[r]); while (rc==ram::Result::ok);
                if (rc!=ram::Result::busy) return false;
            }
        }
        return true;
    }
  private:
    template<class Reader>
    bool describe(const Reader& g,const char* placement,Sizes reserve) {
        auto& m=g.meta();
        if (!placement || !g.has_all_shards() || m.n_layers!=40 || m.n_experts!=384 || m.top_k!=6 ||
            m.hidden!=5120 || m.expert_ff!=2304 || m.context_length!=1048576 || m.compress_ratios.size()<40 ||
            m.kv_source_layers!=std::vector<uint32_t>{2,8,14,20}) return false;
        std::vector<size_t> bytes;
        std::vector<std::array<unsigned,3>> types;
        for (unsigned l=0;l<40;l++) {
            std::array<unsigned,3> t{};
            size_t n=0,j=0;
            for (auto name:{"gate","up","down"}) {
                auto* x=g.find_tensor("blk."+std::to_string(l)+".ffn_"+name+"_exps.weight");
                if (!x || x->n_dims!=3 || x->ne[2]!=384 || x->ne[0]!=(j==2?2304:5120) ||
                    x->ne[1]!=(j==2?5120:2304) || !is_supported_expert_iq_type(x->type)) return false;
                t[j++]=x->type;
                n+=x->n_bytes()/384;
            }
            bytes.push_back(n);
            types.push_back(t);
        }
        if (!ram::load_placement(placement,bytes,384,3*limit,permanent) ||
            !plan.build(bytes,384,permanent,{limit,limit,limit}) || !plan.registered_bytes) return false;
        for (auto b:plan.blobs) {
            auto k=b.key;
            ExpertShardSlice s;
            if (!compute_expert_slice(m.expert_ff,k.expert,k.shard,b.hot,s)) return false;
            auto t=types[k.layer];
            auto x=compute_expert_blob_layout(m.hidden,s.inter_start,s.inter_len,t[0],t[1],t[2]);
            if (x.total_bytes!=b.bytes) return false;
            layout.push_back(x);
        }
        auto report=g.build_dense_report();
        cpu=report.cpu_ram_bytes;
        if (!cpu || cpu>(1ull<<30)) return false;
        for (auto& a:report.tensors) {
            if (a.mode==DenseSplitMode::CpuRam && (a.name!="token_embd.weight" || a.full_bytes!=cpu)) return false;
            dense.push_back({a,{}});
        }
        // Vertical Q8_0 concatenation by placement alone. Keep both names,
        // handles and extents for standalone projections and local checks.
        for (unsigned l=0;l<m.n_layers;++l) {
            const std::string prefix="blk."+std::to_string(l)+".attn_";
            auto find=[&](const std::string& name) {
                return std::find_if(dense.begin(),dense.end(),[&](const Dense& d){return d.info.name==name;});
            };
            auto qa=find(prefix+"q_a.weight"), kv=find(prefix+"kv.weight");
            if (qa==dense.end() || kv==dense.end()) continue;
            if (kv<qa) std::rotate(kv,qa,qa+1);
            else if (kv>qa+1) std::rotate(qa+1,kv,kv+1);
        }
        external=reserve;
        bool fits=true;
        for (unsigned r=0;r<3;r++) {
            auto take=[&](size_t n,size_t& off) {
                if (!n || n>limit) return false;
                off=align_up(slab[r],256);
                slab[r]=off+n;
                return true;
            };
            for (auto& a:dense) if (a.info.mode!=DenseSplitMode::CpuRam && !take(a.info.card_bytes[r],a.offset[r])) return false;
            auto dense_bytes=slab[r];
            if (!take(plan.resident[r],hot[r]) || !take(ordinary*plan.slot[r],slot[r])) return false;
            for (auto source:m.kv_source_layers) {
                size_t ratio=m.compress_ratios[source];
                if (ratio!=(source==20?1u:2u)) return false;
                for (size_t stride:{288,68}) {
                    Plane p{0,m.context_length/ratio*stride,stride,ratio,source};
                    if (!take(p.bytes,p.offset)) return false;
                    planes[r].push_back(p);
                }
            }
            slab[r]=align_up(slab[r],4096);
            if (!reserve[r] || reserve[r]>limit) return false;
            std::fprintf(stderr,"DERIVED rank=%u dense=%zu hot=%zu slots=%zu slab_incl_KV=%zu external=%zu total=%zu cap=%zu registered_host=%zu embedding_host=%zu\n",
                         r,dense_bytes,plan.resident[r],ordinary*plan.slot[r],slab[r],reserve[r],slab[r]+reserve[r],limit,plan.registered_bytes,cpu);
            if (slab[r]+reserve[r]>limit) fits=false;
        }
        return fits;
    }
};

inline bool verified_open(GgufShardSet& g,const std::string& path,std::string& err) {
    namespace fs=std::filesystem;
    std::error_code ec;
    auto dir=fs::canonical(path,ec).parent_path();
    if (ec || !fs::is_regular_file(dir/"VERIFIED",ec)) { err="not VERIFIED"; return false; }
    fs::directory_iterator it(dir,ec),end;
    for (;!ec && it!=end;it.increment(ec)) if (it->path().extension()==".aria2") { err="download active"; return false; }
    if (ec) { err=ec.message(); return false; }
    return g.open_all_shards(path,&err);
}

// KFD creates a queue on sdma_copy, NOT sdma_upload. Prime each on a
// disposable slot before the dense stream. The post-registration USERPTR
// warmup is separate and still required before reading the registered pool.
template<class Device>
bool prime_uploads(Device& dev,const Sizes& scratch) {
    for (unsigned r=0;r<3;r++) if (!scratch[r] || scratch[r]%4 || dev.drain_requested() ||
        !dev.sdma_copy(r,scratch[r],scratch[r]+4,4)) return false;
    return true;
}

// One-shot --iq1m-ram placement. Run before publishing any pointers or
// submitting compute. On failure discard the engine; never reuse an arena.
class RamEngine {
    kfd::Device& dev;
    ram::Session session;
    bool attempted=false;
  public:
    RamImage image;
    Sizes base{};
    std::vector<uint8_t> embedding;
    explicit RamEngine(kfd::Device& d):dev(d),session(d) {}
    bool start(const std::string& path,const char* placement,Sizes reserve,std::string& err,bool lend=true) {
        if (attempted || dev.devices().size()!=3) return false;
        attempted=true;
        GgufShardSet g;
        if (!verified_open(g,path,err) || !image.build(g,placement,reserve) ||
            !ram::host_room(image.cpu+image.plan.registered_bytes)) return false;
        for (unsigned r=0;r<3;r++) if (!(base[r]=dev.vram_arena(r).alloc(image.slab[r],4096))) return false;
        Sizes resident;
        std::vector<ram::Slot> slots;
        if (!image.bind(base,resident,slots,lend)) return false;
        Sizes scratch;
        for (unsigned r=0;r<3;r++) scratch[r]=base[r]+image.slot[r];
        if (!prime_uploads(dev,scratch)) return false;
        std::vector<uint8_t> staging;
        for (auto& d:image.dense) {
            if (dev.drain_requested()) return false;
            if (d.info.mode==DenseSplitMode::CpuRam) {
                if (!g.stream_dense_slice(d.info.name,0,embedding,nullptr,&err) || embedding.size()!=image.cpu) return false;
            } else for (unsigned r=0;r<3;r++) {
                if (!g.stream_dense_slice(d.info.name,r,staging,&d.slice[r],&err) || staging.size()!=d.info.card_bytes[r] ||
                    !dev.sdma_upload(r,base[r]+d.offset[r],staging.data(),staging.size())) return false;
                if (!r && d.info.type==uint32_t(GgmlType::F32)) {
                    if (staging.size()!=d.info.full_bytes || staging.size()%4) return false;
                    d.host_f32.resize(staging.size()/4);
                    std::memcpy(d.host_f32.data(),staging.data(),staging.size());
                }
            }
        }
        std::vector<uint8_t>().swap(staging);
        return embedding.size()==image.cpu && session.start(image.plan,resident,slots,RamImage::ordinary,
            [&](const ram::LoadPlan::Blob& b,void* p)->size_t {
                auto k=b.key;
                ExpertBlobLayout x;
                return g.stream_expert_blob(k.layer,k.expert,k.shard,b.hot,p,b.bytes,&x,&err) ? x.total_bytes : 0;
            });
    }
    // Mandatory before each write (including padded rows, restore or verification).
    bool reserve_context(size_t end) {
        return end<=1048576 && session.healthy() && session.get()->reserve_context(end)==ram::Result::ok;
    }
    ram::Cache* get() const { return session.healthy()?session.get():nullptr; }
    bool close() { return session.close(); }
};
} // namespace vegajet::ds41_iq1m
