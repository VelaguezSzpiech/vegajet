// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_rollback.hpp"
#include <cassert>
#include <functional>
using namespace vegajet;
struct Runtime {
    struct Layer {
        std::vector<uint8_t> win_kv,cmp_kv,cmp_ikey;
        std::vector<float> pool_val,pool_gate;
        std::vector<int32_t> sel_indices;
        bool has_comp=false,has_idx_k=false;
        unsigned compress_ratio=0,cmp_slots_written=0;
        int kv_source_layer=-1,sel_source_layer=-1;
    };
    std::vector<Layer> layer_h_{40};
    std::unique_ptr<ram::Routes> routes_=std::make_unique<ram::Routes>(40,384);
    bool loaded_=true;
    std::vector<uint8_t> cand_mask_;
    std::function<bool(size_t)> reserve_context_fn_;
    unsigned seq_pos_=0;
    uint64_t step_counter_=23;
    Runtime() {
        for (auto& h:layer_h_) h.win_kv.resize(128*528,123);
        for (unsigned l:{2,8,14,20}) {
            auto& h=layer_h_[l]; h.has_comp=h.has_idx_k=true;
            h.compress_ratio=l==20?1:2;
            h.pool_val.resize(512*h.compress_ratio); h.pool_gate=h.pool_val;
        }
        for (unsigned l:{2,8,14,20,24,28,32,36}) layer_h_[l].sel_indices.resize(512,-1);
        for (unsigned l:{28,32,36}) {layer_h_[l].kv_source_layer=20;layer_h_[l].sel_source_layer=int(l);}
    }
    bool append(unsigned pos,bool fail=false) {
        assert(pos==seq_pos_); ++step_counter_; cand_mask_.assign(pos+1,pos%255);
        for (unsigned l=0;l<40;l++) {
            auto& h=layer_h_[l];
            std::fill_n(h.win_kv.data()+(pos%128)*528,528,(l+pos)%255);
            if (!h.sel_indices.empty()) {
                if (pos>=512) std::rotate(h.sel_indices.begin(),h.sel_indices.begin()+1,h.sel_indices.end());
                h.sel_indices[std::min(pos,511u)]=pos;
            }
            if (!h.has_comp) continue;
            auto r=h.compress_ratio;
            h.pool_gate[(pos%r)*512]=pos+1;
            h.pool_val[(pos%r)*512]=-(float(pos)+1);
            if ((pos+1)%r) continue;
            h.cmp_ikey.insert(h.cmp_ikey.end(),68,uint8_t(pos));
            if (l==20 && fail) return false;
            h.cmp_kv.insert(h.cmp_kv.end(),288,uint8_t(pos+1)); ++h.cmp_slots_written;
        }
        ++seq_pos_; return true;
    }
    void check(const Runtime& other) {
        assert(other.seq_pos_==seq_pos_ && step_counter_==other.step_counter_ && cand_mask_==other.cand_mask_);
        for (unsigned l=0;l<40;l++) {
            auto& a=layer_h_[l]; auto& b=other.layer_h_[l];
            assert(a.win_kv==b.win_kv && a.cmp_kv==b.cmp_kv && a.cmp_ikey==b.cmp_ikey);
            assert(a.cmp_slots_written==b.cmp_slots_written && a.pool_gate==b.pool_gate && a.pool_val==b.pool_val);
            assert(a.sel_indices==b.sel_indices);
        }
    }
};
int main() {
    ds41_iq1m::RamRollback tx;
    auto inspect=[](unsigned n,const uint8_t* src,auto picks,auto rings) {
        for (unsigned j=0;j<3;j++) {
            for (unsigned k=0;k<std::min(512u,n);k++) {
                unsigned p=n-std::min(n,512u)+k;
                assert(picks[j][k]==int(p) && src[p*288]==uint8_t(p+1));
            }
            for (unsigned k=0;k<std::min(128u,n);k++) {
                unsigned p=n-1-k;
                assert(rings[j][p%128*528]==(28+4*j+p)%255);
            }
        }
        return true;
    };
    for (unsigned start:{0,1,125,126,127,128,255,511,513}) for (unsigned keep=0;keep<=6;keep++) {
        Runtime test,gold;
        for (unsigned j=0;j<start;j++) {assert(test.append(j));assert(gold.append(j));}
        auto routes=test.routes_.get();
        size_t end=0;
        test.reserve_context_fn_=[&](size_t n){end=n;return true;};
        assert(tx.begin(test,start,6) && !test.routes_ && !tx.begin(test,start,6));
        for (unsigned j=0;j<6;j++) {
            bool fail=!keep && j==4;
            assert(tx.row(test,[&](unsigned pos){return test.append(pos,fail);})!=fail);
            if (fail) break;
            if (j<keep) assert(gold.append(start+j));
        }
        assert(!tx.draft_context(test,test.seq_pos_,inspect));
        assert(tx.finish(test,keep,[&](unsigned pos,unsigned n){return pos==start && n==keep;}));
        assert(routes==test.routes_.get() && end==start+6);
        test.check(gold);
        assert(tx.draft_context(test,start+keep,inspect)==bool(start+keep));
        if(start+keep>=2) {
            auto& sel=test.layer_h_[32].sel_indices;
            int saved=sel[1];sel[1]=sel[0];
            assert(!tx.draft_context(test,start+keep,inspect));
            sel[1]=saved;
            assert(!tx.draft_context(test,start+keep-1,inspect));
        }
        for (unsigned j=0;j<3;j++) {assert(test.append(start+keep+j));assert(gold.append(start+keep+j));}
        test.check(gold);
    }
    Runtime t; t.seq_pos_=1048571; t.reserve_context_fn_=[](size_t){return true;};
    assert(!tx.begin(t,t.seq_pos_,6));
    t.reserve_context_fn_=[](size_t){return false;};
    assert(!tx.begin(t,t.seq_pos_,5));
}
