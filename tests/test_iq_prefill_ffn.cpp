// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_prefill_ffn.hpp"
#include <cassert>
#include <cstdio>
#include <type_traits>
using namespace vegajet;
using namespace ds41_iq1m;
using namespace ds41_iq1m_abi;
using namespace ds41_iq1m_dense_abi;
using F=PrefillKfd::Ffn;
struct Mock {
    alignas(256) uint8_t stage[3][F::wide_stage],ed[3][737280],y[3][327680],ea[3][147456];
    struct {void* host_ptr; uint64_t va,size;} host_stage_{stage,uintptr_t(stage),sizeof stage};
    struct {uint64_t x_off;} hstage_[3]{};
    struct {uint64_t y_f32,ed_f32,ea_f32;} scratch_[3]{};
    bool fp32_act_ref_=true;
    struct {bool push=false;} flow_;
    unsigned ready_mask_=0,sent=0,waited=0,fail=3,groups=0,ops=0;
    Mock& dev_=*this;
    Mock() {
        for (unsigned r=0;r<3;r++) {
            hstage_[r]={r*sizeof(stage[r])};
            scratch_[r]={uintptr_t(y[r]),uintptr_t(ed[r]),uintptr_t(ea[r])};
        }
    }
    bool enqueue_memcpy_async(unsigned r,uint64_t d,uint64_t s,unsigned n) {
        assert(n && n<=F::workspace);
        auto local=[&](uint64_t addr){return addr-uintptr_t(stage[r])<=sizeof(stage[r])-n;};
        assert(local(d)!=local(s));
        if (!r) ++ops;
        std::memcpy(reinterpret_cast<void*>(d),reinterpret_cast<void*>(s),n); return true;
    }
    const char* kernel(unsigned,const std::string&) {return "k";}
    template<class T> bool enqueue_kernel(unsigned r,char,unsigned gx,unsigned gy,unsigned,unsigned,unsigned,unsigned,
                                          const T* a,size_t size,bool ordered) {
        assert(size==sizeof(T) && ordered && gx%256==0);
        if (!r) ++ops;
        auto at=[](uint64_t p){return reinterpret_cast<float*>(p);};
        if constexpr (std::is_same_v<T,DenseF32Args> || std::is_same_v<T,DenseQ5kGuF32Args>) {
            assert(gy==a->m_tokens && a->abi==kDenseAbiMagic);
            for (unsigned j=0;j<gy;j++) at(a->y_out)[a->y_stride*j]=at(a->x_f32)[a->x_stride*j]+1;
        } else if constexpr (std::is_same_v<T,PrefillPairArgs>) {
            auto* slots=reinterpret_cast<const IqSlotDesc*>(a->slots);
            auto* jobs=reinterpret_cast<const PrefillPair*>(a->tasks);
            assert(gy==a->n_tasks && a->abi==kAbiMagic && a->n_slots<=96 && gx==768/8*256);
            bool seen[96]{};
            for (unsigned j=0;j<gy;j++) {
                auto [first,second]=jobs[j];
                assert(first<=second && second<a->n_slots && slots[first].gate_ptr==slots[second].gate_ptr);
                for (auto k:{first,second}) {
                    assert(!seen[k]);seen[k]=true;
                    unsigned id=*reinterpret_cast<const unsigned*>(slots[k].gate_ptr);
                    assert(id%3==r && slots[k].weight==float(id/3));
                    at(a->ea)[k*1024]=at(a->x)[(k/6)*5120]+float(id);
                    if (first==second) break;
                }
            }
            for (unsigned k=0;k<a->n_slots;k++) assert(seen[k]);
        } else {
            const auto* slots=reinterpret_cast<const IqSlotDesc*>(a->slots_ptr);
            assert(a->abi==kAbiMagic);
            if constexpr (std::is_same_v<T,IqGuM1F32Args>) {
                assert(gy==a->n_slots);
                for (unsigned j=0;j<gy;j++) {
                    unsigned id=*reinterpret_cast<const unsigned*>(slots[j].gate_ptr);
                    assert(id%3==r && slots[j].weight==float(id/3));
                    at(a->ea_out)[j*1024]=at(a->x_f32)[0]+float(id);
                }
            } else {
                assert(a->add_to_out==1 && gy==1);
                auto& v=at(a->y_out)[0];
                for (unsigned j=0;j<a->n_slots;j++) v=v*2+at(a->ea_f32)[j*1024];
            }
        }
        return true;
    }
    bool submit_batch(unsigned r){assert(sent==r); if (r==fail) return false; ++sent; return true;}
    bool wait_idle(unsigned r){assert(sent==fail && r==waited); if (++waited==sent) {++groups; sent=waited=0;} return true;}
};
int main() {
    static Mock b;
    static float x[64][5120],dest[3][64][5120];
    float* out[3]={dest[0][0],dest[1][0],dest[2][0]};
    F::Shared shared[3]={{1,2,3,768},{1,2,3,768},{1,2,3,768}};
    ram::Blocking io;
    uint32_t values[384*3],temp[3][36];
    std::vector<ram::Slot> slots;
    for (unsigned r=0;r<3;r++) for (auto& v:temp[r]) slots.push_back({r,&v,sizeof(v)});
    ram::Cache cache(io,slots);
    RamImage image; image.permanent.resize(15360);image.layout.resize(46080);
    for (unsigned i=0;i<384*3;i++) {
        values[i]=i;
        bool resident=i/3<192;
        image.permanent[i/3]=resident;
        auto& lay=image.layout[i];lay.total_bytes=4;lay.gate_type=lay.up_type=19;lay.down_type=22;lay.inter_len=768;
        assert(cache.add({0,i/3,i%3},values+i,4,resident?i%3:ram::any_rank)==ram::Result::ok);
    }
    LayerPlan lp{};lp.hidden=5120;lp.gate_type=19;lp.down_type=22;
    RoutedRow routes[64]{};
    auto run=[&](bool paired,bool wide){
        bool seen[64]{};
        unsigned inflight=0;
        auto check=[&](unsigned i) noexcept {
            assert(!seen[i] && !b.waited && (!b.sent || b.sent==3));
            seen[i]=true;
            if (b.sent) ++inflight;
            for (unsigned r=0;r<3;r++) {
                float expected=float(i+2);
                for (unsigned phase:{0u,1u}) for (auto id:routes[i].ids)
                    if (phase==(id>=192)) expected=expected*2+float(i+3*id+r);
                assert(dest[r][i][0]==expected);
            }
        };
        PrefillKfd::Posts posts(check);
        if (!F::run(b,cache,image,0,lp,shared,routes,64,x[0],out,paired,wide,&posts)) {
            assert(!inflight); return false;
        }
        posts.consume();
        for (auto hit:seen) assert(hit);
        assert(inflight>=48);
        return true;
    };
    for (bool wide:{false,true}) for (bool paired:{false,true}) for (unsigned mode=0;mode<3;mode++) {
        b.ops=b.groups=0;
        for (unsigned i=0;i<64;i++) {
            x[i][0]=float(i);
            for (unsigned j=0;j<6;j++) {
                unsigned id=mode==0?(i*6+j)%192:mode==1?(i%4?j:193+j):((i*73+j*57)%384);
                routes[i].ids[j]=id; routes[i].weights[j]=float(id);
            }
        }
        assert(run(paired,wide));
        if (!mode && wide && paired) assert(b.ops==4*21 && b.groups==4);
        else if (!mode) assert(b.ops==5*34+14-(paired?58:0) && b.groups==6);
    }
    --b.host_stage_.size;
    assert(!run(true,true));
    ++b.host_stage_.size;
    b.fail=1;
    assert(!run(true,true) && !b.sent && !b.waited && cache.reserve_context(1)==ram::Result::busy);
    std::puts("PASS grouped shared/ordered routed FP32 dispatch and poisoned partial rank");
}
