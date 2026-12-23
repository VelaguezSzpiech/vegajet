// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_iq.hpp"
#include <filesystem>

namespace vegajet::ds41_iq1m {
// Single-use calibration or held-out raw decode domain. Never publish a
// truncated step or issue a second route per TP rank. Auto-number steps
// across sequence resets; old traces must not be overwritten. No text.
class Domain {
    enum class State { empty,active,failed,saved } state=State::empty;
    ram::Routes counts{40,384};
    std::filesystem::path stage,final;
    uint64_t step=0;
    unsigned next=0,rows=0;
  public:
    bool begin(const std::filesystem::path& path) {
        if (state!=State::empty || path.empty()) return false;
        state=State::failed;
        final=path; stage=path; stage+=".partial";
        std::error_code ec;
        if (std::filesystem::exists(final,ec) || ec || !std::filesystem::create_directory(stage,ec) ||
            !counts.record_to((stage/"routes.trace").c_str())) return false;
        state=State::active;
        return true;
    }
    template<class Submit,class Drain>
    bool dispatch(ram::Tier& tier,const RamImage& image,uint32_t layer,const RoutedRow* picks,unsigned m,
                  Submit submit,Drain drain,bool split=true) {
        if (state!=State::active) return false;
        state=State::failed;
        if (layer!=next || (layer && m!=rows) ||
            !routed(tier,image,layer,picks,m,submit,drain,split,&counts,step)) return false;
        rows=m;
        if (++next==40) { next=0; ++step; }
        state=State::active;
        return true;
    }
    // Only call after successful target output, not on rejected draft rows.
    bool finish() {
        if (state!=State::active || next || !step) return false;
        state=State::failed;
        if (!counts.end_trace() || !counts.save((stage/"routes.counts").c_str())) return false;
        std::error_code ec;
        std::filesystem::rename(stage,final,ec);
        if (ec) return false;
        state=State::saved;
        return true;
    }
};
} // namespace vegajet::ds41_iq1m
