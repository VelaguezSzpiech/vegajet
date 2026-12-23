// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_HEAD_NO_KERNEL
#include "vj_ds41_head.hip"
#include "vj_dspark_lookup.hpp"
#include "vj_dspark_attention_abi.hpp"
#include "vj_ds41_rope_ring_device.hpp"

using namespace vjds41head;
using vegajet::vm::VjVmOpDesc;

extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_lookup(VjVmOpDesc a) {
    vegajet::vm::dspark_lookup(a, blockIdx.x * 256 + threadIdx.x, gridDim.x * 256);
}

// x and w are the local base-logit row and the matching slice of Markov bias.
// Only the winning id is stored. The target's IoBlock is never a draft destination.
extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_argmax(vjds41spec::HeadArgs a) {
    __shared__ float values[256];
    __shared__ uint32_t ids[256];
    const unsigned i = threadIdx.x;
    float v = -INFINITY;
    uint32_t id = ~0u;
    const auto rowmap = reinterpret_cast<GPCU>(a.ws);  // only the draft interprets ws as a row map
    for (unsigned j = i; j < a.rows; j += 256) {
        const uint32_t global_id = rowmap ? rowmap[j] : a.row0 + j;
        head_merge(v, id, GPCF(a.x)[j] + GPCF(a.w)[j], global_id);
    }
    values[i] = v;
    ids[i] = id;
    __syncthreads();
    if (!i) {
        for (unsigned j = 1; j < 256; ++j) head_merge(v, id, values[j], ids[j]);
        if (a.tp_n > 1) {
            publish_pair(a, v, id);
            if (!wait_and_fold(a, v, id)) return;
        }
        vegajet::bar0::store_nt4(a.out_next, id);
        vegajet::bar0::drain_own_stores();
    }
}

// Logical concat [collapsed hidden, chosen Markov embedding] without a temporary.
extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_confidence(VjVmOpDesc a) {
    __shared__ float sums[256];
    unsigned i = threadIdx.x;
    float v = 0;
    for (unsigned j = i; j < a.cols; j += 256) {
        float x = j < a.aux0 ? GPCF(a.ptr1)[j] : GPCF(a.ptr2)[j - a.aux0];
        v = fmaf(x, GPCF(a.ptr0)[j], v);
    }
    sums[i] = v;
    __syncthreads();
    for (unsigned s = 128; s; s >>= 1) {
        if (i < s) sums[i] += sums[i + s];
        __syncthreads();
    }
    if (!i) GPF(a.ptr3)[0] = sums[0];
}

// Independent row WGs: rotate the tail at pos+1+row, round to BF16,
// quantize FP8/E8M0 in 32-element groups, and write the fixed block slot.
extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_block_store(vjdsparkattn::BlockStoreArgs a) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    if (row >= a.rows || row >= vjdsparkattn::kMaxQueries || tid >= 128u) return;
    float x[4];
    float amax = vj_csa::rope_ring_load<false>(a.kv[row], a.table, a.pos + 1u + row, tid, x);
    #pragma unroll
    for (unsigned mask = 1; mask < 8u; mask <<= 1) {
        const float m = __shfl_xor(amax, mask, 64);
        amax = m > amax ? m : amax;
    }
    vj_csa::rope_ring_store(a.block + 528ull * row, tid, x, amax);
}

using Bytes = const unsigned char __attribute__((address_space(1)))*;
__device__ static float decode(Bytes row, unsigned i) {
    unsigned c = row[i], e = row[512 + i / 32];
    float scale = e ? __uint_as_float(e << 23) : 0x1p-127f;
    return __half2float(__ushort_as_half(((c & 128) << 8) | ((c & 127) << 7))) * (scale * 256.f);
}

// One group per query head. All block rows are visible, including future noise slots.
// Window and block use the same ring-fuse FP8/E8M0 encoding, K == V.
__device__ static __forceinline__ void attention(unsigned h, unsigned pos, unsigned rows, float scale,
                                                  uint64_t qva, uint64_t outva, uint64_t window, uint64_t block,
                                                  uint64_t sinks, float* dot) {
    const unsigned i = threadIdx.x, count = min(pos + 1, 128u);
    const auto q = GPCF(qva) + h * 512;
    auto out = GPF(outva) + h * 512;
    float m = GPCF(sinks)[h], den = 1, x = 0, y = 0;
    for (unsigned j = 0; j < count + rows; ++j) {
        auto row = j < count ? Bytes(window) + j * 528 : Bytes(block) + (j - count) * 528;
        float k = decode(row, i), l = decode(row, i + 256);
        dot[i] = q[i] * k + q[i + 256] * l;
        __syncthreads();
        for (unsigned s = 128; s; s >>= 1) {
            if (i < s) dot[i] += dot[i + s];
            __syncthreads();
        }
        float score = dot[0] * scale;
        __syncthreads();
        float top = fmaxf(m, score), b = expf(m - top), p = expf(score - top);
        den = den * b + p;
        x = x * b + k * p;
        y = y * b + l * p;
        m = top;
    }
    out[i] = x / den;
    out[i + 256] = y / den;
}

extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_attention(VjVmOpDesc a) {
    __shared__ float dot[256];
    attention(blockIdx.x, a.aux0, a.rows, a.eps, a.ptr0, a.ptr4, a.ptr1, a.ptr2, a.ptr3, dot);
}

extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_attention_batch(vjdsparkattn::BatchArgs a) {
    __shared__ float dot[256];
    const unsigned query = blockIdx.y, head = blockIdx.x;
    if (head >= a.heads || query >= a.queries || query >= vjdsparkattn::kMaxQueries) return;
    attention(head, a.pos, a.block_rows, a.scale, a.query[query].q,
              a.query[query].out, a.window, a.block, a.sinks, dot);
}
