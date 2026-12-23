// SPDX-License-Identifier: AGPL-3.0-only
#include <hip/hip_runtime.h>
#include "vj_moonshot.hpp"
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"

namespace {
using namespace moon;
// E4M3FN, normal finite benchmark corpus, unit scale. Alternating +/-1 activation.
__device__ __forceinline__ float fp8(U bits) {
    U f = ((bits & 127u) << 20) + (120u << 23);
    return __uint_as_float(f | ((bits & 128u) << 24));
}
__device__ __forceinline__ float dot8(U b) {
    return (fp8(b) - fp8(b >> 8)) + (fp8(b >> 16) - fp8(b >> 24));
}
// Each 16-lane team owns one row. Each step covers either 16 or 32
// contiguous 96-byte FITQ rings, or a 16 x (96 or 192) dense panel.
__device__ __forceinline__ float consume(const U* panel, U tid, U bytes, bool t3) {
    float acc = 0;
    if (t3) {
        for (U j = (tid & 15) * 24; j < bytes / 4; j += 16 * 24) {
            auto r = fitq_hdr::ring_decode_t3(panel + j, tid >> 4);
            acc += float(fitq_hdr::block(r, 0xff01ff01, 0xff01ff01, 0xff01ff01, 0xff01ff01));
        }
    } else {
        U width = bytes >> 6;
        U base = (tid >> 4) * 24;
        if (width == 48) base *= 2;
        for (U j = tid & 15; j < width; j += 16)
            acc += dot8(panel[base + j]);
    }
    return acc;
}
}

extern "C" __global__ __launch_bounds__(256)
void vj_moonshot_g1_streamer(moon::Stream a) {
    using namespace moon;
    using Pair = U __attribute__((ext_vector_type(2)));
    __shared__ U ring[2 * 768]; // 6144 B; 16 KiB would cap at four WGs/CU
    U tid = threadIdx.x, wg = blockIdx.x, count = a.tile_bytes / 8;
    if (gridDim.x != groups || blockDim.x != threads ||
        (a.tile_bytes != 1536 && a.tile_bytes != 3072)) {
        drain();
        return;
    }
    U panels = (a.t3 ? 6u : 16u) << (count == 192);
    U stride = a.t3 ? 18432u : 49152u;
    auto times = ptr<Word>(a.times) + 2 * wg;
    if (!tid) times[0] = now();
    for (U b = 0; b < a.batches; ++b) {
        U index = b * groups + wg;
        auto input = ptr<const Pair>(a.weights + uint64_t(index * stride));
        float dot = 0;
        // Prime, steady state, drain. Next panel fetches precede current
        // panel decode. The end barrier also protects the reused slot.
        for (U p = 0; p <= panels; ++p) {
            Pair x{}, y{};
            if (p < panels) {
                if (tid < count) x = __builtin_nontemporal_load(input + tid);
                if (tid + threads < count) y = __builtin_nontemporal_load(input + tid + threads);
            }
            U read_offset = fitq_hdr::mul24((p-1)&1, 768);
            if (p) dot += consume(ring + read_offset, tid, a.tile_bytes, a.t3);
            if (p < panels) {
                U* dst = ring + (768 - read_offset);
                if (tid < count) { dst[2*tid] = x.x; dst[2*tid+1] = x.y; }
                if (tid + threads < count) { dst[512+2*tid] = y.x; dst[513+2*tid] = y.y; }
                input += count;
            }
            sync();
        }
        for (U d = 8; d; d >>= 1) dot += __shfl_down(dot, d, 16);
        if (!(tid & 15)) ptr<float>(a.output)[index * rows + (tid >> 4)] = dot;
    }
    sync();
    if (!tid) times[1] = now();
    drain();
}
