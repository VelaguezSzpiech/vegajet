// SPDX-License-Identifier: AGPL-3.0-only
// CPU only. The shared dense emulation has storage for 32 lanes.
#include "tests/iq_dense_host/hip/hip_runtime.h"
static float wave_xor(float v,unsigned d) {
    static float p[6][64];
    const unsigned lane=threadIdx.x&63;
    auto& tree=p[stage++];
    tree[lane]=v;
    return (lane&d)?0.f:tree[lane+d];
}
#define __shfl_xor wave_xor
