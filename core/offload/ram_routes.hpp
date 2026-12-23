// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_tier.hpp"
#include <fstream>
#include <vector>

namespace vegajet::ram {
// Record once per routed row, before splitting into shards. No prompt text.
// A step is one verifier batch or raw step; adjacent equal step/layer rows form a union.
class Routes {
    uint32_t layers, experts;
    std::vector<uint64_t> counts;
    std::ofstream trace;
  public:
    Routes(uint32_t l,uint32_t e) : layers(l),experts(e),counts(size_t(l)*e) {}
    bool record_to(const char* path) { trace.open(path); return bool(trace); }
    bool row(uint64_t step,uint32_t layer,const uint32_t* ids,size_t n) {
        if (layer>=layers || !ids || !n || n>experts) return false;
        for (size_t j=0;j<n;j++) {
            if (ids[j]>=experts) return false;
            for (size_t k=0;k<j;k++) if (ids[j]==ids[k]) return false;
        }
        if (trace.is_open()) {
            trace << step << ' ' << layer;
            for (size_t j=0;j<n;j++) trace << ' ' << ids[j];
            trace << '\n';
            if (!trace) return false;
        }
        for (size_t j=0;j<n;j++) ++counts[size_t(layer)*experts+ids[j]];
        return true;
    }
    bool end_trace() {
        if (!trace.is_open()) return false;
        trace.close();
        return bool(trace);
    }
    bool save(const char* path) {
        if (trace.is_open() && !trace.flush()) return false;
        std::ofstream out(path);
        for (size_t i=0;i<counts.size();i++) out << i/experts << ' ' << i%experts << ' ' << counts[i] << '\n';
        out.close();
        return bool(out);
    }
};
// Ordered dense file: layer expert bytes hot. Hot = permanent on every TP
// rank. Validate against metadata before committing any placement changes.
inline bool load_placement(const char* path,const std::vector<size_t>& layer_bytes,
                           uint32_t experts,size_t capacity,std::vector<uint8_t>& hot) {
    std::ifstream in(path);
    std::vector<uint8_t> result;
    if (!in || layer_bytes.empty() || !experts) return false;
    for (size_t l=0;l<layer_bytes.size();l++) {
        for (uint32_t e=0;e<experts;e++) {
            size_t layer,id,n,flag;
            if (!(in>>layer>>id>>n>>flag) || layer!=l || id!=e || !n || n!=layer_bytes[l] || flag>1)
                return false;
            if (flag) {
                if (n>capacity) return false;
                capacity-=n;
            }
            result.push_back(uint8_t(flag));
        }
    }
    in >> std::ws;
    if (!in.eof() || in.bad()) return false;
    hot.swap(result);
    return true;
}
} // namespace vegajet::ram
