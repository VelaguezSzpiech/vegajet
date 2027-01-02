// SPDX-License-Identifier: AGPL-3.0-only
// Index scan of sparse attention shared by the cards: every card scans some of the chats and sends the selected blocks to the others.
#include "ops/kernels/q4/q4_dev.hiph"
#include "ops/kernels/q4/q4_abi_scan.hpp"

using namespace vegajet::q4;

__device__ __forceinline__ void put_cell(uint64_t p, uint32_t at, uint64_t cell) {
#ifdef Q4_EMU
    if (p) VJ_GLOBAL_PTR(uint64_t, p)[at] = cell;
#else
    if (p) __builtin_nontemporal_store(cell, VJ_GLOBAL_PTR(uint64_t, p) + at);
#endif
}

// Grid (M, 1). A row that this card has scanned goes to the peers, any other row is waited for. A stock cell holds two block numbers of 16 bits (one full ID in the long ABI)
// and the tag above them, so a cell is either complete or old.
extern "C" __global__ __launch_bounds__(256) void VJ_Q4_QSA_SYMBOL(vj_q4_scan_share)(const ScanShareKA a) {
    static_assert(kScanCells * kScanIdsPerCell == kIdxMaxBlocks);
    const uint32_t m = blockIdx.x, t = threadIdx.x;
    if (m >= a.M || ((VJ_GLOBAL_PTR(const uint32_t, a.positions)[m] + 1u) >> 2) <= a.blocks || t * 2u >= a.blocks) return;  // short chats read everything
    constexpr bool wide = kScanIdsPerCell == 1u;
    for (uint32_t j = 0; j < (wide ? 2u : 1u); ++j) {
        const uint32_t at = m * kScanCells + (wide ? 2u * t + j : t);
        uint32_t* top = VJ_GLOBAL_PTR(uint32_t, a.top_blocks) + m * a.blocks + t * 2u;
        if (m >= a.first && m < a.first + a.count) {
            const uint64_t cell = (uint64_t(a.tag) << 32) | (wide ? top[j] : ((top[1] << 16) | top[0]));
            put_cell(a.tx[0], at, cell);
            put_cell(a.tx[1], at, cell);
            continue;
        }
        if (!a.rx) return;  // a card without keys and values needs no selection
        uint2 c;
#ifdef Q4_EMU
        memcpy(&c, VJ_GLOBAL_PTR(const uint64_t, a.rx) + at, 8);
        if (c.y != a.tag) { *VJ_GLOBAL_PTR(uint32_t, a.status) = 1u; return; }
#else
        const uint64_t* from = VJ_GLOBAL_PTR(const uint64_t, a.rx) + at;
        const uint64_t start = __builtin_amdgcn_s_memrealtime();
        for (;;) {
            asm volatile("global_load_dwordx2 %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)" : "=&v"(c) : "v"(from) : "memory");
            if (c.y == a.tag) break;
            const uint64_t waited = __builtin_amdgcn_s_memrealtime() - start;  // limits as in m5n::ar_cells
            uint32_t* status = VJ_GLOBAL_PTR(uint32_t, a.status);
            if (waited > 50000000ull || (waited > 1250ull && __atomic_load_n(status, __ATOMIC_RELAXED))) {
                __atomic_store_n(status, 1u, __ATOMIC_RELAXED);
                return;
            }
        }
#endif
        if (wide) top[j] = c.x;
        else {
            top[0] = c.x & 65535u;
            top[1] = c.x >> 16;
        }
    }
}
