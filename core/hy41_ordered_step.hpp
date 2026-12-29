// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_step.hpp"
#include <cstring>
namespace vegajet::hy41 {
// Single-token, mirrored sparse cache or window. Caller validates the original
// buffers and selection. There is no hidden state or auxiliary allocation.
inline bool ordered_step(Launch& x) {
    if (!x.kernel || std::strcmp(x.kernel,"vj_hy41_attend") || x.gy != 1 ||
        x.block != 256 || x.bytes != sizeof(AttendKA) || x.layer >= kLayers) return false;
    AttendKA a;
    std::memcpy(&a,x.ka,sizeof a);
    if (!a.qh || !a.cache || !a.sinks || !a.lat || !a.nh || a.nh != x.gx ||
        a.nh > kMaxHeads || a.pos >= kMaxContext || a.sparse != unsigned(is_sparse(x.layer)) ||
        (a.sparse && a.pos >= kMirrored) || bool(a.sel) != (a.sparse && a.pos >= kTopPositions)) return false;
    x.kernel="vj_hy41_ordered";
    x.block=1024;
    return true;
}
// Validate the actual launch before activation, not a separately constructed
// plan. contains(rank, address, bytes) must check one local allocation only.
// A GPU-generated list cannot be inspected on the host before launch. Refuse
// indexed sparse here unless the caller has the immutable host selection.
template<class Contains>
inline bool ordered_check(unsigned rank, unsigned gx, unsigned gy, unsigned block,
                          const void* ptr, unsigned bytes, Contains contains,
                          const uint32_t* pools=nullptr, unsigned count=0) {
    if (rank>=kCards || !ptr || bytes!=sizeof(AttendKA) || gy!=1 || block!=1024) return false;
    AttendKA a{};
    std::memcpy(&a,ptr,sizeof a);
    if (a.pad || a.sparse>1 || a.pos>=kMaxContext || (a.sparse && a.pos>=kMirrored) ||
        a.nh!=head_range(a.sparse?1:2,rank).count || gx!=a.nh ||
        bool(a.sel)!=bool(a.sparse && a.pos>=kTopPositions)) return false;
    const uint64_t cache_rows=a.sparse ? (a.pos/kPool+1)*kPool : kWindowRing;
    const uint64_t addresses[]={a.qh,a.cache,a.sinks,a.lat,a.sel};
    const uint64_t lengths[]={a.nh*kKvRow*4ull,cache_rows*kCacheRowBytes,a.nh*4ull,a.nh*kKvRank*4ull,kTopPools*4ull};
    for (unsigned i=0;i<(a.sel?5u:4u);++i) {
        const uint64_t p=addresses[i], n=lengths[i];
        if (!p || (p&3) || n>UINT64_MAX-p || !contains(rank,p,n)) return false;
        for (unsigned j=0;j<i;++j) if (p<addresses[j]+lengths[j] && addresses[j]<p+n) return false;
    }
    if (!a.sel) return !pools && !count;
    if (!pools || count!=kTopPools || pools[count-1]!=a.pos/kPool) return false;
    for (unsigned j=1;j<count;++j) if (pools[j]<=pools[j-1]) return false;
    return true;
}
} // namespace vegajet::hy41
