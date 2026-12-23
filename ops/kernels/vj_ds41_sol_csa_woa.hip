// SPDX-License-Identifier: AGPL-3.0-only
// Included by sol_csa. Producers come first only as a scheduling hint.
// A helper samples readiness ONCE. The publishing head also drains tickets,
// so even an adversarial all-helpers-first schedule needs no forward progress
// from another WG. Each loop iteration owns a distinct four-row tile.
extern "C" __global__ __launch_bounds__(256, 6) __attribute__((amdgpu_num_vgpr(40))) void vj_ds41_sol_csa_woa(
        vjds41spec::MlaLatentArgs a, vjraw::WoA w) {
    const vjsol::Drain drain;
    const unsigned h0 = csa_head0(a), lh = csa_local_heads(a), end = h0 + lh;
    const unsigned first = h0 / 8, groups = (end + 7) / 8 - first;
    const unsigned id = blockIdx.x, tid = threadIdx.x;
    unsigned visible = 0;
    if (!csa_validate_args(a, &visible) || !a.os || !(a.flags & 1) || a.pos > 512 || visible > 512 ||
        a.heads != 64 || lh < 16 || lh > 24 || gridDim.x != 4 * lh + 512 * groups ||
        ((a.flags >> 1) & 127) != h0 % 8 || (a.flags >> 24) != (8 - end % 8) % 8 ||
        w.x != a.oq + 8192ull * first || !w.w || !w.y || w.rows != 1024 || w.dg != 4096 || w.m != 1) {
        if (a.status && !tid && !id) *reinterpret_cast<csa_gu32*>(a.status) = 1;
        return;
    }
    const bool producer = id < 4 * lh;
    if (producer && !sol_head<true>(a)) return;
    const unsigned g = producer ? (h0 + id / 4) / 8 - first : (id - 4 * lh) % groups;
    const unsigned base = (first + g) * 8;
    // Scratch aliasing can recycle the query allocation for the result.
    // In that case only the last head (and later helpers) may start ANY row.
    const bool alias = w.y < a.qh + 2048ull * lh && a.qh < w.y + 4096ull * groups;
    const unsigned required = alias ? lh : min(end, base + 8) - max(h0, base);
    const unsigned queue = alias ? 0 : g, span = alias ? groups : 1;
    // Words 1..3 of a padded plane counter line; word 0 belongs to sol_head.
    auto state = reinterpret_cast<csa_gu32*>(a.os + vjsol::kCsaCount) + queue * 16 + 1;
    __shared__ unsigned ticket;
    if (producer) __threadfence();
    __syncthreads();
    if (!tid) {
        const unsigned n = producer ? __hip_atomic_fetch_add(state, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1
                                    : __hip_atomic_load(state, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        ticket = n == required ? __hip_atomic_fetch_add(state + 1, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
                               : ~0u;
    }
    __syncthreads();
    if (ticket < 256 * span) {
        __threadfence();
        do {
            const unsigned tile = queue * 256 + __builtin_amdgcn_readfirstlane(ticket);
            auto args = w;
            args.x += 8192ull * (tile / 256);
            vjraw::woa_tile<false>(args, tile * 4, groups);
            __syncthreads();
            if (!tid) ticket = __hip_atomic_fetch_add(state + 1, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
        } while (ticket < 256 * span);
    }
    // Every helper (even an early one) and exactly one WG per head retire.
    // No reset can race a delayed claimant. Subsequent dispatch is AQL ordered.
    if (!tid && __hip_atomic_fetch_add(state + 2, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1 ==
                    required + 512 * span) {
        for (unsigned i = 0; i < 3; ++i)
            __hip_atomic_store(state + i, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}
