// Waves 0 and 1 hit __syncthreads(); wave 2 exits early. In mode 0 wave 2 exits before the
// barrier waves park; in mode 1 it exits after they have parked.
#include <hip/hip_runtime.h>
#define K extern "C" __global__
K void barrier_early(unsigned* out, unsigned mode, unsigned pre, unsigned late, unsigned post) {
  const unsigned t = threadIdx.x, wave = t >> 6;
  unsigned x = t + 1u;
  if (wave < 2) {
    if (mode == 0)
      for (unsigned i = 0; i < pre; ++i) asm volatile("v_add_u32 %0, %0, %1" : "+v"(x) : "v"(i));
    __syncthreads();
    for (unsigned i = 0; i < post; ++i) asm volatile("v_add_u32 %0, %0, %1" : "+v"(x) : "v"(i));
    out[t] = x;
  } else {
    if (mode != 0)
      for (unsigned i = 0; i < late; ++i) asm volatile("v_add_u32 %0, %0, %1" : "+v"(x) : "v"(i));
    out[t] = x;
  }
}
