// SPDX-License-Identifier: AGPL-3.0-only
// D06. Reduced FP32 fixture, not device math. Only W_vocab * hidden can
// batch across slots. The corrected argmax feeds the next rank-128 step.
#pragma once
#include "common.hpp"
#include "trial_config.hpp"
#include <array>
#include <stdexcept>

namespace vegajet::hy41::trials {
struct D06Config {
    uint32_t dim = 32, vocab = 512, slots = 3;
    float limit = .80f;
    bool valid() const {
        return dim && dim <= 32 && vocab && slots && slots <= 3 && limit >= 0 && limit <= 1;
    }
};
struct D06Model {
    D06Config cfg;
    std::vector<float> hidden, embed, down, vocab_w, correction, conf_w;
    static D06Model synthetic(D06Config cfg, uint64_t seed) {
        if (!cfg.valid()) throw std::invalid_argument("D06 geometry");
        D06Model m;
        m.cfg = cfg;
        Rng rng(seed);
        auto fill = [&](size_t n) {
            std::vector<float> x(n);
            for (float& a : x) a = rng.signed_f32() * .25f;
            return x;
        };
        size_t d = cfg.dim, v = cfg.vocab;
        m.hidden = fill(cfg.slots*d);
        m.embed = fill(v*d);
        m.down = fill(kLcRank*2*d);
        m.vocab_w = fill(v*d);
        m.correction = fill(v*kLcRank);
        m.conf_w = fill(d+kLcRank);
        return m;
    }
    bool valid() const {
        size_t d = cfg.dim, v = cfg.vocab;
        return cfg.valid() && hidden.size()==cfg.slots*d && embed.size()==v*d &&
            down.size()==kLcRank*2*d && vocab_w.size()==v*d && correction.size()==v*kLcRank && conf_w.size()==d+kLcRank;
    }
};
struct D06SlotResult {
    bool active = false, skipped = true;
    uint32_t token = 0xfffffffeu;
    float confidence = 0;
    std::vector<float> logits;
};
struct D06Result {
    std::vector<D06SlotResult> slots;
    uint32_t active_slots=0, skipped_projections=0, sequential_vocab_proj=0,
             batched_vocab_proj=0, low_chain_steps=0, base_rows=0;
    bool early_raw_exit=false, valid=false;
};
inline D06Result project_draft(const D06Model& m, const std::vector<float>& conf, bool gated) {
    D06Result r;
    const auto [d,v,n,limit] = m.cfg;
    if (!m.valid() || (!conf.empty() && conf.size()!=n)) return r;
    for (float x : conf) if (!(x>=0 && x<=1)) return r;
    r.slots.resize(n);
    // Native shared projection is already batched. Candidate defers this
    // independent work until the first confidence has cleared the gate.
    auto project_base = [&] {
        for (auto& s : r.slots) s.logits.assign(v,0.f);
        for (size_t t=0; t<v; ++t)
            for (size_t j=0; j<d; ++j)
                for (size_t i=0; i<n; ++i)
                    r.slots[i].logits[t] += m.vocab_w[t*d+j]*m.hidden[i*d+j];
        ++r.batched_vocab_proj;
        r.base_rows=n;
    };
    if (!gated) project_base();
    float product=1;
    size_t prev=0; // synthetic anchor
    for (size_t i=0; i<n; ++i) {
        auto& s=r.slots[i];
        std::array<float,kLcRank> low{};
        for (size_t k=0; k<kLcRank; ++k) {
            const float* w=m.down.data()+2*k*d;
            for (size_t j=0; j<d; ++j) low[k]+=w[j]*m.hidden[i*d+j];
            for (size_t j=0; j<d; ++j) low[k]+=w[d+j]*m.embed[prev*d+j];
            if (!std::isfinite(low[k])) return r;
        }
        ++r.low_chain_steps;
        float z=0;
        for (size_t j=0; j<d; ++j) z+=m.conf_w[j]*m.hidden[i*d+j];
        for (size_t k=0; k<kLcRank; ++k) z+=m.conf_w[d+k]*low[k];
        if (!std::isfinite(z)) return r;
        s.confidence=conf.empty()?1.f/(1.f+std::exp(-z)):conf[i];
        product*=s.confidence;
        if (!i && gated) {
            if (product<limit) { r.early_raw_exit=true; break; }
            project_base();
        }
        for (size_t t=0; t<v; ++t)
            for (size_t k=0; k<kLcRank; ++k) s.logits[t]+=m.correction[t*kLcRank+k]*low[k];
        if (!finite_vec(s.logits)) return r;
        prev=s.token=argmax_lowest(s.logits.data(),v);
        s.active=true; s.skipped=false;
        ++r.sequential_vocab_proj;
        ++r.active_slots;
        if (product<limit) break; // native skip applies AFTER the failing slot
    }
    r.skipped_projections=n-r.active_slots; // skipped corrections, not base rows
    r.valid=true;
    return r;
}
inline D06Result d06_existing_skip(const D06Model& m, const std::vector<float>& c={}) { return project_draft(m,c,false); }
inline D06Result d06_first_slot_gate(const D06Model& m, const std::vector<float>& c={}) { return project_draft(m,c,true); }
inline bool d06_run(const TrialFlags& flags, const D06Model& m, const std::vector<float>& c, D06Result& out) {
    out=project_draft(m,c,flags.d06);
    return flags.d06;
}
} // namespace vegajet::hy41::trials
