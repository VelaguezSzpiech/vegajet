// SPDX-License-Identifier: AGPL-3.0-only
// Fills one weight share with the synthetic values of core/hy41_synth.hpp. Also compiled for the CPU (HY41_EMU).
#ifdef HY41_EMU
#include "tests/hy41_emu.hpp"
#ifndef GP
#define GP(T, v) reinterpret_cast<T*>(v)
#endif
#else
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_global_ptr.hiph"
#define GP(T, v) VJ_GLOBAL_PTR(T, v)
#endif
#include "core/hy41_synth.hpp"

// Grid ceil(words / 256): thread t of group g writes word g * 256 + t and nothing else.
extern "C" __global__ __launch_bounds__(256) void vj_hy41_synth_fill(const vegajet::hy41::SynthKA a) {
    const uint64_t w = uint64_t(blockIdx.x) * 256u + threadIdx.x;
    if (w < a.words) GP(uint32_t, a.dst)[w] = vegajet::hy41::synth_word(a, uint32_t(w));
}
// The same for the joined orders.
extern "C" __global__ __launch_bounds__(256) void vj_hy41_synth_join(const vegajet::hy41::SynthJoinKA k) {
    const uint64_t w = uint64_t(blockIdx.x) * 256u + threadIdx.x;
    if (w < k.words) GP(uint32_t, k.dst)[w] = vegajet::hy41::synth_join_word(k, uint32_t(w));
}
