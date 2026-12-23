#pragma once
#include <array>
#include <cstdint>

namespace vegajet::ds41_iq1m {
// Single-sequence M1. No ownership: borrowed rank-0 key planes, each only
// writable after the engine has successfully reserved its context prefix.
struct IndexState {
    static constexpr unsigned limit=1u<<20;
    struct Plane { uint64_t va=0; unsigned written=0; } plane[4]{};
    static int source(unsigned layer) {
        switch(layer) {
            case 2:return 0; case 8:return 1; case 14:return 2;
            case 20:case 24:case 28:case 32:case 36:return 3;
            default:return -1;
        }
    }
    // Compact ids live only until the next publication/reset. The first
    // 64 KiB of the score allocation stays free for masked-site scores.
    static constexpr unsigned pack_min=32768, list_words=2049;
    static constexpr uint64_t list_offset=65536, packed_offset=131072;
    static_assert(packed_offset+16384*68<=limit*4);
    uint32_t blocks[list_words]{};
    bool compact=false;
    unsigned packed_rows(unsigned n) const { return 16384-((0u-n)&7); }
    bool list_valid(unsigned n) const {
        if (n<pack_min || n>limit || blocks[2048]!=2048 || blocks[2047]!=(n-1)/8) return false;
        for (unsigned j=1;j<2048;j++) if (blocks[j-1]>=blocks[j]) return false;
        return true;
    }
    bool remap(int32_t* ids,unsigned n) const {
        if (!compact || mask_n!=n || !list_valid(n) || !valid(ids,packed_rows(n))) return false;
        for (unsigned j=0;j<512;j++) ids[j]=8*blocks[ids[j]/8]+(ids[j]&7);
        return valid(ids,n);
    }
    unsigned mask_n=0;
    void reset() { mask_n=0; for(auto& p:plane)p.written=0; }
    uint64_t address(unsigned layer,unsigned first,unsigned count) const {
        int i=source(layer);
        const unsigned cap=limit/(i==3?1:2);
        if(i<0 || layer>20 || !count || first>plane[i].written || first>=cap ||
            count>cap-first || !plane[i].va) return 0;
        return plane[i].va+68ull*first;
    }
    void published(unsigned layer,unsigned n) {
        const int i=source(layer);
        if(i<0 || layer>20 || n>limit/(i==3?1:2)) { reset(); return; }
        plane[i].written=n;
        if(layer==20)mask_n=0;
    }
    using Replicas=std::array<std::array<uint64_t,4>,2>;
    struct Score {uint64_t q,key,weights,score; uint32_t n,heads,dim;};
    struct Cut { unsigned first,rows; };
    static constexpr unsigned split_min=limit/2;
    static constexpr Cut cut(unsigned n,unsigned rank) {
        if (rank>=3 || n<split_min || n>limit) return {};
        const unsigned m=n/768*256;
        // Never share a score cache line between the local shader and a
        // peer push, even at an odd length. Last x16 rank owns the tail.
        return {rank*m,rank==2?n-2*m:m};
    }
    Replicas peers{};
    bool distributed() const { return peers[0][0]!=0; }
    bool set_peers(const Replicas& in) {
        if (distributed()) return false;
        // Each VA is a reserved prefix of a distinct full key plane. The
        // same RAM loan frontier protects the replicas on all three ranks.
        uint64_t base[12]{}, end[12]{};
        for (unsigned j=0;j<12;j++) {
            unsigned i=j%4;
            if (plane[i].written) return false;
            base[j]=j<4?plane[i].va:in[j/4-1][i];
            end[j]=base[j]+68ull*limit/(i==3?1:2);
            if (!base[j] || base[j]%4 || end[j]<base[j]) return false;
            for (unsigned k=0;k<j;k++) if (base[j]<end[k] && base[k]<end[j]) return false;
        }
        peers=in;
        return true;
    }
    struct Select {uint64_t score,sel,mask; uint32_t n,flags,block,top;};
    bool args(unsigned layer,unsigned n,uint64_t tmp,uint64_t score,Score& a,Select& b) const {
        int i=source(layer);
        if(i<0 || n<=512 || n>limit/(i==3?1:2) || !tmp || !score || !plane[i].va ||
           plane[i].written!=n || (layer>20 && mask_n!=n))return false;
        a={tmp,plane[i].va,tmp+16384,score,n,32,128};
        b={score,tmp+16512,score+limit*4,n,layer<20?0u:layer==20?1u:2u,8,2048};
        if (compact && layer>20 && n>=pack_min) {
            a.n=b.n=packed_rows(n);
            a.key=score+packed_offset;
            b.flags=0;
        }
        return true;
    }
    static bool valid(const int32_t* ids,unsigned n) {
        if(!ids || n<512 || n>limit)return false;
        for(unsigned j=0;j<512;j++) if(unsigned(ids[j])>=n || (j && ids[j]<=ids[j-1]))return false;
        return true;
    }
};
static_assert(sizeof(IndexState::Select)==40 && sizeof(IndexState::Score)==48);
} // namespace vegajet::ds41_iq1m
