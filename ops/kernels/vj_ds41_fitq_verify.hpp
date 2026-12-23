// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
namespace fitq_verify {
using U = uint32_t;
constexpr U max_m=12, slots=6;
// 36 aliases the M6 grid. M12 alone pairs two disjoint runs of Group indices.
constexpr U gu_g37=37;
static_assert(gu_g37%slots && gu_g37*2>=max_m*slots);
// One descriptor per candidate slot. Only the first occurrence owns tiles.
struct Group { U id, count, owner[max_m]; };
// The routed dy plane is dead by the time shared W4 runs. Reuse its prefix
// for nibble-order Q8, scale/sum pairs and two FP32 [M][768] matrices.
constexpr U w4_meta = max_m*5120, w4_gu = w4_meta + max_m*160*8;
static_assert(w4_gu + 2*max_m*768*4 <= 2*slots*5120*4); // even at M=2
struct alignas(8) W4Gu {
    uint64_t gate, up, x, work, eaq, eas, easum;
    U m;
    float limit;
};
static_assert(sizeof(W4Gu)==64);
// Fused inverse/sign/SwiGLU and down's signed global Q8 frame.
struct alignas(8) GuBridge {
    uint64_t gate, up, signs_out, signs_in, frames;
};
static_assert(sizeof(GuBridge)==40);
struct alignas(8) Prep { uint64_t ids, groups; U m, experts; };
static_assert(sizeof(Prep)==24 && sizeof(Group)==56);
constexpr U max_experts=384;
struct PrunePrep { Prep base; uint64_t weights; U kmin, reserved; };
static_assert(sizeof(PrunePrep)==40);
inline constexpr char prune_symbol[]="vj_ds41_fitq_groups_prune";
#ifdef __HIPCC__
#define FQ_HD __host__ __device__ __forceinline__
#else
#define FQ_HD inline
#endif
FQ_HD U gu_next_job(U p) { return p+gu_g37; }
// Rank new experts by weight, then slot. Leave non-standard router rows
// intact (including duplicates and inactive slots); preserve status checks.
template<class I, class W>
FQ_HD bool standard_row(I ids, W w, U experts) {
    for (U i=0;i<slots;++i) {
        if (ids[i]>=experts || !(w[i]>0.f)) return false;
        for (U j=0;j<i;++j) if (ids[i]==ids[j]) return false;
    }
    return true;
}
template<class I, class W, class S>
FQ_HD bool admit(I ids, W w, S seen, U j, U experts, U kmin) {
    U id=ids[j];
    if (id>=experts || seen[id]) return true;
    U rank=0;
    for (U i=0;i<slots;++i) {
        U e=ids[i];
        if (e>=experts || seen[e] || !(w[i]>w[j] || (w[i]==w[j] && i<j))) continue;
        ++rank;
    }
    return rank<kmin;
}
template<class I, class W>
FQ_HD float reweight(I ids, W w, U j, U experts) {
    float total=0, kept=0;
    for (U i=0;i<slots;++i) {
        total+=w[i];
        if (ids[i]<experts) kept+=w[i];
    }
    return ids[j]>=experts ? 0.f : kept>0.f && kept!=total ? w[j]*(total/kept) : w[j];
}
// Encode all matches in one token, including repeated slots. Compute once
// using the first slot's frame and scatter to every matching destination.
template<class In, class Out> FQ_HD void classify(In ids, U p, U m, U experts, Out g) {
    U id=ids[p];
    g->id=id;
    g->count=0;
    if (id>=experts) return;
    for (U j=0;j<p;++j) if (ids[j]==id) return;
    U n=0;
    for (U t=0;t<m;++t) {
        U mask=0;
        for (U j=0;j<slots;++j) if (ids[t*slots+j]==id) mask|=1u<<j;
        if (mask) g->owner[n++]=(t<<8)|mask;
    }
    g->count=n;
}
FQ_HD U frame_offset(U owner, bool down) {
    U t=(owner>>8)&15; // four-bit token index; slot offset fits a u24 multiply
    return down ? (t*slots+U(__builtin_ctz(owner&63)))*784 : t*5136;
}
// Both verify kernels split x4 into two b64 planes. For each word, the
// 16 tile bases cover all even banks exactly once. Adjacent rows in a
// half wave start on opposite parities.
FQ_HD U ring_index(U lane,U j) {
    U base=lane*12+2*(lane>>3);
    U index=base+2*(j>>2)+(j&1)+((j&2) ? 196 : 0);
#ifdef __HIP_DEVICE_COMPILE__
    // Finish the address before entering the K loop. Otherwise LLVM
    // carries the individual subexpressions through all twelve chains.
    asm("" : "+v"(index));
#endif
    return index;
}
#undef FQ_HD
}
