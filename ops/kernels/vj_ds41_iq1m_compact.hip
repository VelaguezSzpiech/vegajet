// SPDX-License-Identifier: AGPL-3.0-only
#include <hip/hip_runtime.h>
#include <stdint.h>

// One WG, four Wave64 ballots per stripe. The build selector sets all
// valid bytes of a block alike; even a partial newest block has byte 0.
extern "C" __global__ __launch_bounds__(256) void vj_ds41_iq1m_compact(
    const uint8_t* mask, uint32_t* list, uint32_t n) {
    __shared__ uint32_t counts[4];
    const unsigned tid=threadIdx.x, wave=tid/64, lane=tid%64;
    unsigned base=0;
    for (unsigned start=0;start<n;start+=2048) {
        const unsigned row=start+8*tid;
        const bool take=row<n && mask[row];
        const uint64_t bits=__ballot(take);
        if (!lane) counts[wave]=__popcll(bits);
        __syncthreads();
        unsigned offset=base+__popcll(bits&((1ull<<lane)-1));
#pragma unroll
        for (unsigned w=0;w<4;w++) {
            if (w<wave) offset+=counts[w];
            base+=counts[w];
        }
        __syncthreads();
        if (take && offset<2048) list[offset]=row/8;
    }
    if (!tid) list[2048]=base;
    __builtin_amdgcn_s_waitcnt(0);
}

// One WG per selected 544-byte block. Never read a partial tail or a
// stale list on a failed scan. The host checks count before consuming.
extern "C" __global__ __launch_bounds__(256) void vj_ds41_iq1m_gather(
    const uint32_t* keys, const uint32_t* list, uint32_t* packed, uint32_t n) {
    const unsigned b=blockIdx.x, i=threadIdx.x;
    if (i<136 && list[2048]==2048) {
        unsigned at=136*list[b]+i;
        if (at<17*n) packed[136*b+i]=keys[at];
    }
    __builtin_amdgcn_s_waitcnt(0);
}
