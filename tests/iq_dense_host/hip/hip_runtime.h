// SPDX-License-Identifier: AGPL-3.0-only
// Only for test_iq_dense_lanes.cpp, never put this on a HIP include path.
#ifndef VJ_DENSE_HOST_CHECK
#error CPU lane test only
#endif
#define __expf expf
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __builtin_amdgcn_sched_barrier(x) ((void)0)
#define __builtin_amdgcn_readfirstlane(x) (x)
struct Id { unsigned x, y; } threadIdx, blockIdx;
// Visit lanes 63..0. Only lower halves at each tree level feed lane 0.
// Paired GU uses 20 term transfers, 6 reductions and the final xor32.
static unsigned stage;
static float partial[32][64];
static float __shfl_xor(float v, unsigned d) {
    unsigned t = threadIdx.x % 64;
    auto& p = partial[stage++];
    p[t] = v;
    // A 16-lane tree also has a contributing lane 16. In descending
    // emulation only the lower partner of each xor pair needs its peer.
    return (t & d) ? 0.f : p[t+d];
}
inline int __builtin_amdgcn_sdot4(int a,int b,int c,bool) {
    for (unsigned j=0;j<32;j+=8) c+=int8_t(a>>j)*int8_t(b>>j);
    return c;
}
