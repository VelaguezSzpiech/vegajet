// SPDX-License-Identifier: AGPL-3.0-only
// Shared geometry and Wave64 selection schedule for the R3/K6 logits router.
#pragma once

#include "vj_router_math.h"

namespace vj_r3k6 {

inline constexpr char kSymbol[] = "vj_router_sqrtsf_topp_r3k6";
inline constexpr int kThreads = 3 * VJ_ROUTER_WAVE;
inline constexpr int kKeep = 8;  // power-of-two shortlist, >= every runtime cap
inline constexpr int kTopK = 6;

// Preserve the general router's total order (including -0 == +0 and real -inf
// before padding). Do not quantize or truncate the FP32 key to fit in one word.
VJ_HD uint64_t key(float selection, uint32_t expert) {
    uint32_t bits;
    __builtin_memcpy(&bits, &selection, sizeof(bits));
    if (bits == 0x80000000u) bits = 0;
    const uint32_t order = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return (static_cast<uint64_t>(order) << 32) | static_cast<uint64_t>(~expert);
}

VJ_HD uint32_t expert(uint64_t packed) { return ~static_cast<uint32_t>(packed); }

// Bitonic compare-exchange: within the current sequence, low lanes take the
// larger key for descending order. CPU emulation uses the same lane mapping.
template <unsigned Distance, unsigned AscendingBit>
VJ_HD bool take_high(unsigned lane) {
    return ((lane & Distance) == 0) != ((lane & AscendingBit) != 0);
}

// Input: adjacent 8-lane lists sorted descending. Compare rank i with rank
// 7-i of the peer list. The larger keys are precisely the top 8 of the union
// and form a bitonic sequence; three steps sort them. Each side gets a copy,
// so this also works when the smaller lists have already been replicated.
template <unsigned Peer, class Ops>
VJ_HD auto merge8(typename Ops::Value x) {
    x = Ops::template peer_max<Peer | (kKeep - 1)>(x);
    x = Ops::template exchange<4, 0>(x);
    x = Ops::template exchange<2, 0>(x);
    return Ops::template exchange<1, 0>(x);
}

template <class Ops>
VJ_HD auto shortlist(typename Ops::Value x) {
    x = Ops::template exchange<1, 2>(x);
    x = Ops::template exchange<2, 4>(x);
    x = Ops::template exchange<1, 4>(x);
    x = Ops::template exchange<4, 0>(x);
    x = Ops::template exchange<2, 0>(x);
    x = Ops::template exchange<1, 0>(x);
    x = merge8<8, Ops>(x);
    x = merge8<16, Ops>(x);
    return merge8<32, Ops>(x);
}

template <class Ops>
VJ_HD auto finish(typename Ops::Value x) {
    // Three 8-key lists and one all-zero padding list in lanes 0..31.
    return merge8<16, Ops>(merge8<8, Ops>(x));
}

}  // namespace vj_r3k6
