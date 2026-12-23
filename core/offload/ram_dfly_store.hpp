// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_dfly_dense.hpp"
#include "ram_dfly_launch.hpp"
#include <map>

namespace vegajet::ram::dfly {
// Plan before backbone admission. Include bytes() in RamImage's external
// reserve, plus draft scratch, code and the target's own external bytes.
// Load only at a drained boundary after SDMA warm-up; no concurrent guesses.
class Store final: private ImageSink {
  public:
    using Sizes=std::array<size_t,3>;
    struct Frame { uint64_t ids,weights,aq,as,fq,fs,partial; };
  private:
    struct Slice { size_t offset,bytes,used; };
    enum class State { empty,planning,planned,writing,ready,failed } state=State::empty;
    std::array<std::map<std::string,Slice>,3> table;
    Sizes size{},base{};
    bool fp=false;
    using Write=bool(*)(void*,unsigned,uint64_t,const void*,size_t);
    Write write=nullptr;
    void* device=nullptr;
    bool metadata_only() const override { return state==State::planning; }
    bool put(unsigned rank,const std::string& name,size_t off,size_t total,const void* p,size_t n) override {
        constexpr size_t limit=4ull<<30;
        if (rank>=3 || !n || total>limit || off>total || n>total-off) return false;
        if (metadata_only() && !off) {
            size_t start=(size[rank]+255)&~size_t(255);
            if (start>limit-total || !table[rank].emplace(name,Slice{start,total,0}).second) return false;
            size[rank]=start+total;
        }
        auto it=table[rank].find(name);
        if (it==table[rank].end()) return false;
        auto& dst=it->second;
        if (dst.bytes!=total || dst.used!=off) return false;
        if (!metadata_only() && (!p || !write(device,rank,base[rank]+dst.offset+off,p,n))) return false;
        dst.used+=n;
        return true;
    }
    bool walk(const SafetensorsSet& st) {
        DenseImage dense(st,*this);
        if (!dense.ends()) return false;
        for (unsigned l=0;l<3;l++) {
            if (!dense.layer(l)) return false;
            for (unsigned e=0;e<128;e++) if (!expert(st,l,e,*this,fp)) return false;
        }
        for (auto& rank:table) for (auto& item:rank) {
            auto& s=item.second;
            if (s.used!=s.bytes) return false;
            s.used=0;
        }
        return true;
    }
  public:
    bool plan(const SafetensorsSet& st,bool fp4) {
        if (state!=State::empty) return false;
        state=State::planning; fp=fp4;
        if (!walk(st)) { state=State::failed; return false; }
        for (auto& n:size) n=(n+4095)&~size_t(4095);
        state=State::planned;
        return true;
    }
    Sizes bytes() const { return state==State::planned || state==State::ready ? size : Sizes{}; }
    bool fp4() const { return fp; }
    template<class Device>
    bool load(const SafetensorsSet& st,Device& dev,const Sizes& budget) {
        if (state!=State::planned || dev.devices().size()!=3 || dev.drain_requested()) return false;
        for (unsigned r=0;r<3;r++) if (budget[r]<size[r]) return false;
        state=State::failed;
        for (unsigned r=0;r<3;r++) {
            base[r]=dev.vram_arena(r).alloc(size[r],4096);
            if (!base[r] || base[r]%4096 || base[r]>UINTPTR_MAX-size[r]) return false;
        }
        device=&dev;
        write=[](void* ptr,unsigned r,uint64_t dst,const void* p,size_t n) {
            auto& d=*static_cast<Device*>(ptr);
            return !d.drain_requested() && d.sdma_upload(r,dst,p,n);
        };
        state=State::writing;
        bool ok=walk(st);
        device=nullptr; write=nullptr;
        state=ok && !dev.drain_requested()?State::ready:State::failed;
        return state==State::ready;
    }
    uint64_t va(unsigned rank,const std::string& name) const {
        if (state!=State::ready || rank>=3) return 0;
        auto it=table[rank].find(name);
        return it==table[rank].end()?0:base[rank]+it->second.offset;
    }
    bool bind(unsigned layer,const std::array<Frame,3>& frames,std::array<Jobs,3>& jobs) const {
        if (layer>=3 || state!=State::ready) return false;
        for (unsigned r=0;r<3;r++) {
            auto w=[&](const char* name){return va(r,std::to_string(layer)+"."+name);};
            auto e=w(fp?"E.fp4":"E.q2");
            auto n=inter[layer][r];
            const auto& f=frames[r];
            jobs[r].gu={e,w("sh1"),w("sh1.s"),w("sh3"),w("sh3.s"),f.ids,f.aq,f.as,f.fq,f.fs,n,6};
            jobs[r].down={e,w("sh2"),w("sh2.s"),f.ids,f.weights,f.fq,f.fs,f.partial,n,6};
            if (!jobs[r].valid(n)) return false;
        }
        return true;
    }
};
} // namespace vegajet::ram::dfly
