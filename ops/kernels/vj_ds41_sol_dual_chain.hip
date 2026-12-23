// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_SOL_DUAL_CHAIN
#define sol_chain_quad sol_chain_quad_repo
#include "vj_ds41_sol_dual.hip"
#undef sol_chain_quad
#include "vj_ds41_sol_chain.hip"

namespace vjds41trunk_b {
// No ordering assumption on WG admission. The last dual producer also drains
// tickets, even if every helper has already sampled not-ready and retired.
extern "C" __global__ __launch_bounds__(512, 6) void vj_ds41_sol_dual_chain(
        DualQkvRmsArgs d, vjds41spec::AttnChainArgs a) {
    const vjsol::Drain drain;
    const unsigned t = threadIdx.x;
    const bool producer = blockIdx.x < vjsol::kDualGrid;
    if (producer) {
        sol_dual_produce(d);
        __threadfence();
    }
    // Padding in the zero-initialized first RMS counter line. Include mix
    // and both RMS tails in the fan-in: chain outputs may recycle dual inputs.
    auto state = vjg<unsigned>(d.counters + 64);
    __shared__ unsigned ticket;
    __syncthreads();
    if (!t) {
        const unsigned n = producer ? __hip_atomic_fetch_add(state, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1
                                    : __hip_atomic_load(state, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        ticket = n == vjsol::kDualGrid ? __hip_atomic_fetch_add(state + 1, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
                                       : ~0u;
    }
    __syncthreads();
    // One ring tile, ceil(side_pairs/512) side tiles, then 64 rows per tile.
    const unsigned side = gridDim.x - vjsol::kDualGrid - vjsol::kChainHelpers;
    const unsigned end = side + a.rows / 64;
    if (ticket < end) {
        __threadfence();
        const auto advance = [&]() {
            __syncthreads();
            if (!t) ticket = __hip_atomic_fetch_add(state + 1, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
        };
        // Ticket zero cannot recur. Keep the ring out of the projection loop
        // so its per-lane addresses and quant constants never live across it.
        if (!ticket) {
            sol_chain_rope_ring(a.ring, 0, 1);
            advance();
        }
        while (ticket < side) {
            const unsigned tile = __builtin_amdgcn_readfirstlane(ticket) - 1;
            vj_csa::attn_chain_side_pair(a.ring, tile * 512 + t);
            advance();
        }
        while (ticket < end) {
            sol_chain_tile(a, (__builtin_amdgcn_readfirstlane(ticket) - side) * 16);
            advance();
        }
    }
    // Include early helpers in retirement. Only the last retiree resets;
    // reuse is ordered by the next AQL packet, never by polling.
    if (!t && __hip_atomic_fetch_add(state + 2, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1 == gridDim.x)
        for (unsigned i = 0; i < 3; ++i)
            __hip_atomic_store(state + i, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
} // namespace vjds41trunk_b
