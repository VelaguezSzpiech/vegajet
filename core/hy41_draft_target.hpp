// SPDX-License-Identifier: AGPL-3.0-only
// CPU adapter for the plain TP3 StepBuilder. Host addresses only. The caller
// owns the buffers, weights, step dispatcher and embedding/Engram reader.
#pragma once
#include "core/hy41_draft_verify.hpp"
#include "core/hy41_step.hpp"
#include <cstring>
#include <span>

namespace vegajet::hy41::draft {
class CpuTarget {
    std::span<const CardWeights,kCards> w;
    std::span<const StepBuffers,kCards> b;
    std::vector<uint32_t> history;
    unsigned tag, context;
    float router_scale;
public:
    CpuTarget(std::span<const CardWeights,kCards> weights, std::span<const StepBuffers,kCards> buffers,
              std::span<const uint32_t> prefix, unsigned next_exchange, unsigned capacity, float scale)
        :w(weights), b(buffers), history(prefix.begin(),prefix.end()), tag(next_exchange), context(capacity), router_scale(scale) {
        if (context>kMirrored || prefix.size()>context || tag<1 || tag>65535) throw std::invalid_argument("target capacity/tag");
        for (auto id:history) if (id>=kVocab) throw std::invalid_argument("prefix token");
    }
    unsigned next_exchange() const { return tag; }
    // load(in,id,previous,second_previous) fills embedding and Engram; missing ids are -1.
    // dispatch(card,launch) executes one Launch, e.g. the step_flow CPU emulator.
    template<class Load,class Dispatch>
    unsigned row(unsigned pos,unsigned id,Anchor& out,Load&& load,Dispatch&& dispatch) {
        if (pos>=context || pos>history.size() || out.pos!=pos+1 || id>=kVocab) throw std::invalid_argument("target row");
        history.resize(pos); // remove any rejected suffix before the next Engram lookup
        auto prev=[&](unsigned d)->int64_t { return pos>=d ? int64_t(history[pos-d]) : -1; };
        StepInputs in{};
        load(in,id,prev(1),prev(2));
        fill_rope(in,pos);
        uint64_t peers[kCards];
        for (unsigned c=0;c<kCards;c++) peers[c]=b[c].inbox;
        std::array<std::vector<Launch>,kCards> lists;
        for (unsigned c=0;c<kCards;c++) {
            if (*reinterpret_cast<const unsigned*>(b[c].status)) throw std::runtime_error("prior exchange failure");
            std::memcpy(reinterpret_cast<void*>(b[c].inputs),&in,sizeof in);
            lists[c]=StepBuilder({c,kCards,pos,hy41::kLayers,router_scale,tag},w[c],b[c],peers).list;
            if (lists[c].size()!=lists[0].size()) throw std::runtime_error("unequal target lists");
        }
        out.have=0;
        for (size_t j=0;j<lists[0].size();j++) {
            const Launch& op=lists[0][j];
            for (unsigned c=0;c<kCards;c++) dispatch(c,lists[c][j]);
            for (unsigned c=0;c<kCards;c++) {
                auto& status=*reinterpret_cast<unsigned*>(b[c].status);
                // CPU-only: the earlier serialized cards may have observed an empty peer cell.
                if (status && !std::strcmp(op.kernel,"vj_hy41_hc_site")) {
                    status=0;
                    dispatch(c,lists[c][j]);
                }
                if (status) throw std::runtime_error("target exchange failed");
            }
            if (!std::strcmp(op.kernel,"vj_hy41_attend"))
                out.capture(op.layer,pos<kTopPositions?nullptr:reinterpret_cast<const unsigned*>(b[0].sel));
        }
        tag=next_tag(tag,hy41::kLayers);
        std::memcpy(out.head.data(),reinterpret_cast<const void*>(b[0].cur),kDim*sizeof(float));
        Best winner{-INFINITY,kVocab};
        for (unsigned c=0;c<kCards;c++) {
            Best local;
            std::memcpy(&local,reinterpret_cast<const void*>(b[c].best),sizeof local);
            auto v=vocab_range(c);
            if (!std::isfinite(local.value) || local.id<v.begin || local.id>=v.end()) throw std::runtime_error("target argmax");
            if (std::memcmp(out.head.data(),reinterpret_cast<const void*>(b[c].cur),kDim*sizeof(float))) throw std::runtime_error("unequal target heads");
            if (local.value>winner.value || (local.value==winner.value && local.id<winner.id)) winner=local;
        }
        out.bonus=winner.id;
        out.check();
        history.push_back(id);
        return winner.id;
    }
};
} // namespace vegajet::hy41::draft
