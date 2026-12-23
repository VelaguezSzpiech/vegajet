// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_routes.hpp"
#include <array>
#include <algorithm>
#include <memory>

namespace vegajet::ds41_iq1m {
// Undo log for the host KV layout of Ds41Iq1mEngine. Correctness reference
// for serial M1 verification only. Capture BEFORE each row. Compressed rows
// append, but the window wraps and the ratio-two pool may be half full.
// A different device/packed layout must not silently reuse this adapter.
struct RamRollback {
    RamRollback()=default;
    RamRollback(const RamRollback&)=delete;
    RamRollback& operator=(const RamRollback&)=delete;

    template<class Engine>
    bool begin(Engine& e,unsigned pos,unsigned rows) {
        if (owner || !e.loaded_ || !rows || rows>6 || pos>1048576-rows ||
            e.seq_pos_!=pos || e.layer_h_.size()!=40 || !e.reserve_context_fn_ ||
            !e.reserve_context_fn_(pos+rows)) return false;
        // Never feed rejected routes into placement. Calibration runs are
        // raw-only; do not interleave with domain recording.
        routes=std::move(e.routes_);
        start=pos; target=rows; captured=complete=0; owner=&e;
        return true;
    }

    // Read-only correctness hook for a DFly2 reference run. Only committed
    // rows: no draft may observe a rejected tail. The caller owns the engine
    // exclusively and must consume the borrowed host pointers synchronously.
    template<class Engine,class Visitor>
    bool draft_context(const Engine& e,unsigned anchor,Visitor visit) const {
        if (owner || !anchor || anchor>1048576-6 || !e.loaded_ || e.seq_pos_!=anchor ||
            !e.routes_ || e.layer_h_.size()!=40) return false;
        const auto& src=e.layer_h_[20];
        if (!src.has_comp || src.compress_ratio!=1 || src.cmp_slots_written!=anchor ||
            src.cmp_kv.size()!=size_t(anchor)*288) return false;
        std::array<const uint8_t*,3> rings{};
        std::array<const int32_t*,3> picks{};
        for (unsigned j=0;j<3;j++) {
            const auto& h=e.layer_h_[28+4*j];
            if (h.win_kv.size()!=128*528 || h.sel_indices.size()!=512 ||
                h.kv_source_layer!=20 || h.sel_source_layer!=int(28+4*j)) return false;
            rings[j]=h.win_kv.data();
            picks[j]=h.sel_indices.data();
            // Native indexer publishes sorted, distinct ids and pads with -1.
            for (unsigned k=0;k<512;k++) {
                int32_t p=picks[j][k];
                if (k>=anchor ? p!=-1 : p<0 || unsigned(p)>=anchor || (k && p<=picks[j][k-1])) return false;
            }
        }
        return visit(anchor,src.cmp_kv.data(),picks,rings);
    }

    // Must run under exclusive ownership. A failed forward still has a
    // saved frame. Drain, then finish(...,0,...) and abort the request.
    template<class Engine,class Forward>
    bool row(Engine& e,Forward forward) {
        unsigned pos=start+complete;
        if (owner!=&e || captured!=complete || complete>=target || e.seq_pos_!=pos ||
            e.layer_h_.size()!=40) return false;
        auto& f=frames[complete];
        f.step=e.step_counter_; f.mask=e.cand_mask_;
        for (unsigned l=0;l<40;l++) {
            auto& h=e.layer_h_[l]; auto& d=f.layers[l];
            if (h.win_kv.size()!=128*528) return false;
            std::copy_n(h.win_kv.data()+(pos%128)*528,528,d.window.begin());
            const bool source=l==2 || l==8 || l==14 || l==20;
            if (h.has_comp!=source) return false;
            if (source) {
                const unsigned r=l==20?1:2;
                if (h.compress_ratio!=r || h.cmp_slots_written!=pos/r || !h.has_idx_k ||
                    h.pool_val.size()!=r*512 || h.pool_gate.size()!=r*512) return false;
            }
            d.count=h.cmp_slots_written;
            if (h.cmp_kv.size()!=size_t(d.count)*288 || h.cmp_ikey.size()!=size_t(d.count)*68) return false;
            d.pool=h.pool_val; d.gate=h.pool_gate; d.selected=h.sel_indices;
        }
        ++captured;
        if (!forward(pos) || e.seq_pos_!=pos+1) return false;
        ++complete;
        return true;
    }

    // Caller retires every GPU reader first. Restore also handles a partial
    // failed forward which appended an index key but not its latent. Keep the
    // reservation high water: the tier must never lend reclaimed pages again.
    // External callback commits exactly `keep` staged history + seed rows.
    template<class Engine,class History>
    bool finish(Engine& e,unsigned keep,History history) {
        if (&e!=owner || keep>complete || (keep && complete!=target) || e.layer_h_.size()!=40) return false;
        while (captured>keep) {
            auto& f=frames[--captured];
            unsigned pos=start+captured;
            for (unsigned l=0;l<40;l++) {
                auto& h=e.layer_h_[l]; auto& d=f.layers[l];
                if (h.win_kv.size()!=128*528 || h.cmp_kv.size()<size_t(d.count)*288 ||
                    h.cmp_ikey.size()<size_t(d.count)*68) return false;
                std::copy(d.window.begin(),d.window.end(),h.win_kv.data()+(pos%128)*528);
                h.cmp_slots_written=d.count;
                h.cmp_kv.resize(size_t(d.count)*288); h.cmp_ikey.resize(size_t(d.count)*68);
                h.pool_val.swap(d.pool); h.pool_gate.swap(d.gate); h.sel_indices.swap(d.selected);
            }
            e.cand_mask_.swap(f.mask); e.step_counter_=f.step; e.seq_pos_=pos;
        }
        e.routes_=std::move(routes); owner=nullptr;
        return e.seq_pos_==start+keep && history(start,keep);
    }
  private:
    struct Patch {
        std::array<uint8_t,528> window;
        uint32_t count;
        std::vector<float> pool,gate;
        std::vector<int32_t> selected;
    };
    struct Frame {
        std::array<Patch,40> layers;
        std::vector<uint8_t> mask;
        uint64_t step;
    };
    std::array<Frame,6> frames;
    std::unique_ptr<ram::Routes> routes;
    unsigned start=0,target=0,captured=0,complete=0;
    void* owner=nullptr;
};
} // namespace vegajet::ds41_iq1m
