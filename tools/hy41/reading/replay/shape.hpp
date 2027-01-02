// SPDX-License-Identifier: AGPL-3.0-only
// Exact prefix replay can retain whole native reader batches only. A 128-row
// paired batch is one arithmetic unit even when its leading 64 IDs match.
#pragma once
#include "core/hy41_layout.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace vegajet::hy41::replay {
using IDs=std::vector<uint32_t>;
constexpr uint32_t max_context=1048576u;

constexpr bool eligible(uint32_t way,uint32_t width) {
    return (way==31u && width==128u) || (way==26u && width==64u);
}
constexpr uint32_t cut(uint32_t n,uint32_t width) {
    return n && (width==128 || width==64) ? ((n-1u)/width)*width : 0u;
}
constexpr uint32_t batch_rows(uint32_t width,uint32_t real) {
    return width==128u && real<=64u ? 64u : width;
}

// PrefixRam and the native ring checkpoint share exactly these spans. Copy
// their already-fenced host bytes instead of transferring each ring twice.
constexpr uint64_t ring_size(uint32_t layer) {
    return is_sparse(layer)?kRawRing*512ull:uint64_t(kWindowRing)*kCacheRowBytes;
}
constexpr uint64_t ring_bytes=(kLayers-kSparseLayers)*uint64_t(kWindowRing)*kCacheRowBytes+
                              kSparseLayers*kRawRing*512ull;
template<class Buffers>
uint8_t* mirrored(std::vector<uint8_t>& image,const Buffers& b,uint64_t va,uint64_t bytes) {
    if(image.size()!=ring_bytes || !va || !bytes)
        throw std::invalid_argument("prefix replay: invalid ring image");
    uint64_t at=0;
    for (uint32_t l=0;l<kLayers;++l) {
        const uint64_t target=is_sparse(l)?b.raw[l]:b.window[l];
        if(va==target) {
            if(bytes!=ring_size(l) || at+bytes>image.size())
                throw std::logic_error("prefix replay: invalid ring span");
            return image.data()+at;
        }
        at+=ring_size(l);
    }
    return nullptr;
}

struct Tile {
    uint32_t index,begin,real,padded,buffer;
    bool more;
    bool operator==(const Tile&) const=default;
};

// Used directly by Prompt::read as well as by the CPU launch-shape proof.
// The suffix never starts at a partial pair. All dispatch coordinates remain
// absolute, including the double buffer parity and the padded suffix.
struct Schedule {
    const uint32_t length,width,first,count;
    Schedule(uint32_t n,uint32_t w,uint32_t from,uint32_t context)
      : length(n),width(w),first(w?from/w:0u),count(w && n?1u+(n-1u)/w:0u) {
        if (!n || n>context || context>max_context || (w!=64u && w!=128u) ||
            from>=n || from%w || uint64_t(count)*w>context)
            throw std::invalid_argument("prefix replay: invalid reader boundary");
    }
    Tile tile(uint32_t index) const {
        if(index<first || index>=count) throw std::out_of_range("prefix replay: invalid tile");
        const uint32_t begin=index*width;
        const uint32_t real=std::min(width,length-begin);
        return {index,begin,real,batch_rows(width,real),index&1u,index+1u<count};
    }
};

struct Plan {
    const uint32_t length,width;
    const bool reader,enabled;
    const uint32_t boundary;
    Plan(uint32_t n,uint32_t way,uint32_t w,uint32_t trigger,bool allowed)
        : length(n),width(w),reader(n>=trigger),
          enabled(allowed && reader && eligible(way,w)),
          boundary(enabled?cut(n,w):0u) {
        if(!n || n>=max_context || !trigger) throw std::invalid_argument("prefix replay: request size");
    }
    bool valid_cut(uint32_t at) const {
        return enabled && at && at<=boundary && !(at%width);
    }
    uint32_t snapshot(const IDs& request,const IDs& previous,uint32_t saved) const {
        // A snapshot is one boundary. Earlier branches cannot be reconstructed
        // by rounding the current ring back or borrowing generated IDs.
        if (!valid_cut(saved) || request.size()!=length || previous.size()<saved) return 0u;
        return std::equal(previous.begin(),previous.begin()+saved,request.begin()) ? saved : 0u;
    }
};

// A generation starts with the previous image invalidated. Only its final
// successful completion can publish a replacement. A cancelled read never
// makes an intermediate ring into a later session's resume point.
class Transaction {
    Plan p;
    uint32_t start=0,previous=0;
    bool selected=false,ready=false,finished=false;
public:
    explicit Transaction(Plan plan):p(plan){}
    void select(uint32_t at,bool restored_snapshot) {
        if(selected || (at && !p.valid_cut(at)) || (restored_snapshot && !at))
            throw std::logic_error("prefix replay: invalid restore");
        selected=true;
        start=previous=at;
        ready=restored_snapshot && at==p.boundary;
    }
    bool capture_restored() const {
        return selected && !ready && start && start==p.boundary;
    }
    void captured(uint32_t at) {
        if(!selected || !p.boundary || at!=p.boundary || at!=previous || ready || finished)
            throw std::logic_error("prefix replay: misplaced checkpoint");
        ready=true;
    }
    bool progress(uint32_t n) {
        if (!selected || !p.reader || finished || n<=previous ||
            n!=std::min(p.length,previous+p.width))
            throw std::logic_error("prefix replay: broken tile sequence");
        if (previous==p.boundary && p.boundary && !ready)
            throw std::logic_error("prefix replay: missed boundary");
        previous=n;
        return n==p.boundary && n!=0;
    }
    uint32_t finish(bool completed) {
        if(!selected || finished) throw std::logic_error("prefix replay: invalid completion");
        finished=true;
        if(!completed) return 0;
        if ((p.reader && previous!=p.length) || bool(p.boundary)!=ready)
            throw std::logic_error("prefix replay: incomplete prefill");
        return ready?p.boundary:0u;
    }
};
}  // namespace vegajet::hy41::replay
