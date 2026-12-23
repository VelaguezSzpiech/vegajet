// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_engine.hpp"
#include <cassert>
using namespace vegajet;
using namespace ds41_iq1m;
struct Mock {
    ModelMeta m;
    std::unordered_map<std::string,GgufTensorInfo> table;
    const ModelMeta& meta() const { return m; }
    bool has_all_shards() const { return true; }
    const GgufTensorInfo* find_tensor(const std::string& n) const { return &table.at(n); }
    DenseSplitReport build_dense_report() const {
        DenseSplitReport d;
        d.cpu_ram_bytes=455065600;
        d.tensors.push_back({"token_embd.weight",13,DenseSplitMode::CpuRam,d.cpu_ram_bytes});
        auto add=[&](unsigned layer,bool qa) {
            uint64_t n=(qa?1280:512)*5440ull;
            auto name="blk."+std::to_string(layer)+(qa?".attn_q_a.weight":".attn_kv.weight");
            d.tensors.push_back({name,unsigned(GgmlType::Q8_0),DenseSplitMode::Replicated,n,{n,n,n}});
        };
        add(0,false); add(1,true);
        d.tensors.push_back({"fake",13,DenseSplitMode::Replicated,2500000000,{2500000000,2100000000,2500000000}});
        add(0,true); add(1,false);
        return d;
    }
    Mock() {
        m.n_layers=40; m.n_experts=384; m.top_k=6; m.hidden=5120; m.expert_ff=2304;
        m.context_length=1048576; m.kv_source_layers={2,8,14,20};
        m.compress_ratios.assign(40,2); m.compress_ratios[20]=1;
        std::ofstream out("mock.place");
        for (unsigned l=0;l<40;l++) {
            size_t bytes=0;
            for (std::string part:{"gate","up","down"}) {
                auto& t=table["blk."+std::to_string(l)+".ffn_"+part+"_exps.weight"];
                t.type=unsigned(l<30?GgmlType::IQ1_S:GgmlType::IQ2_XXS);
                t.n_dims=3; t.ne[0]=5120; t.ne[1]=2304; t.ne[2]=384;
                if (part=="down") std::swap(t.ne[0],t.ne[1]);
                bytes+=t.n_bytes()/384;
            }
            for (unsigned e=0;e<384;e++) out<<l<<' '<<e<<' '<<bytes<<' '<<(e<270)<<'\n';
        }
        out.close(); assert(out);
    }
};
int main() {
    struct Lazy {
        unsigned count=0,fail=3;
        bool drain_requested() const { return false; }
        bool sdma_copy(unsigned r,size_t d,size_t s,size_t n) {
            assert(r==count++ && d==(r+1)*4096 && s==d+4 && n==4);
            return r!=fail;
        }
    } dev;
    assert(prime_uploads(dev,{4096,8192,12288}) && dev.count==3);
    dev={0,1}; assert(!prime_uploads(dev,{4096,8192,12288}) && dev.count==2);
    Mock g;
    RamImage a;
    Sizes s{1ull<<30,1ull<<30,1ull<<30};
    assert(a.build(g,"mock.place",s));
    unsigned pairs=0;
    for (size_t i=0;i<a.dense.size();++i) if (a.dense[i].info.name.find("attn_q_a.")!=std::string::npos) {
        const auto& kv=a.dense.at(i+1);
        assert(kv.info.name==a.dense[i].info.name.substr(0,6)+"attn_kv.weight");
        for (unsigned r=0;r<3;++r) assert(kv.offset[r]==a.dense[i].offset[r]+1280*5440);
        ++pairs;
    }
    assert(pairs==2);
    assert(a.layout.size()==46080 && a.layout[0].inter_len==768 && a.layout[810].inter_len==1024);
    assert(a.layout[811].inter_len==512 && a.layout[815].inter_len==1024);
    Sizes base{4096,4096,4096},resident;
    std::vector<ram::Slot> slots;
    assert(a.bind(base,resident,slots));
    for (unsigned r=0;r<3;r++) {
        assert(a.planes[r].size()==8 && resident[r]==base[r]+a.hot[r]);
        std::vector<std::pair<size_t,size_t>> intervals;
        for (auto v:slots) if (v.rank==r) {
            size_t off=uintptr_t(v.data)-base[r];
            assert(off>=a.slot[r] && off+v.bytes<=a.slab[r]);
            intervals.emplace_back(off,off+v.bytes);
            if (v.safe_tokens!=SIZE_MAX) {
                bool found=false;
                for (auto p:a.planes[r]) if (off>=p.offset && off+v.bytes<=p.offset+p.bytes) {
                    assert(v.safe_tokens==(off-p.offset)/p.stride*p.ratio); found=true;
                }
                assert(found);
            }
        }
        std::sort(intervals.begin(),intervals.end());
        assert(intervals.size()>200);
        for (size_t i=1;i<intervals.size();i++) assert(intervals[i-1].second<=intervals[i].first);
    }
    s[2]=RamImage::limit-a.slab[2];
    assert(a.build(g,"mock.place",s));
    ++s[2]; assert(!a.build(g,"mock.place",s));
    g.m.compress_ratios[20]=2; assert(!a.build(g,"mock.place",{1,1,1}));
    std::remove("mock.place");
}
