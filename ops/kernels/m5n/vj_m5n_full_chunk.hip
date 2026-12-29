// SPDX-License-Identifier: AGPL-3.0-only
// Full 2048-selected K8/V4 rows only. Grid M x 16, block 256.
#include "ops/kernels/m5n/vj_m5n_lanes_rows.hiph"
#include "ops/kernels/m5n/vj_m5n_attn_body.hiph"
#define VJ_KERNARG(T) (const __attribute__((address_space(4))) T*)__builtin_amdgcn_kernarg_segment_ptr()
#ifndef FLY
#define FLY 2
#endif
#ifndef QPART
#define QPART 2
#endif
#ifndef HEADS
#define HEADS 3
#endif
namespace {
static_assert(kChunk == 128 && kHeadDim == 256 && kKvRow == 400 && kAttnTopk == 2048);
static_assert(sizeof(AttnChunkLanesKA) == 232);
static_assert((QPART == 1 || QPART == 2) && (HEADS == 2 || HEADS == 3 || HEADS == 6) && 32 % FLY == 0);
// Every query read completes before the value phase reuses this storage.
// Three heads per pass keeps the workgroup below 16 KiB.
union Scratch {
    uint4 query[6 * 16];
    float sum[4 * HEADS * 256];
};
struct Tile {
    Scratch phase;
    float qs[12];
    float p[6 * 128];
};
__device__ __forceinline__ int dot16(uint4 k, uint4 q, int s) {
    return sdot4(k.w, q.w, sdot4(k.z, q.z, sdot4(k.y, q.y, sdot4(k.x, q.x, s))));
}
template <unsigned NH> __device__ __forceinline__ void chunk(Tile& tile, const AttnChunkArgs& a) {
    const unsigned t = blockIdx.x, c = blockIdx.y, i = threadIdx.x, l = M5N_LANE, w = i >> 6;
    auto* const prob = tile.p;
    const auto* const sel = a.sel + t * 2048 + c * 128;
    // One resident index per key, duplicated across the two 32-lane halves.
    // The lower half supplies the common row, each half shuffles its own scale.
    const unsigned myrow = sel[w + 4 * (l & 31)];
    const float myscale = reinterpret_cast<const float*>(a.kv + size_t(myrow) * kKvRow + kVScaleOffset)[l >> 5];
    const auto* const q = a.q + t * NH * kQRow;
    if (i < NH * 16) tile.phase.query[i] = load_u4(q + (i >> 4) * kQRow, i & 15);
    if (i < NH * 2) tile.qs[i] = reinterpret_cast<const float*>(q + (i >> 1) * kQRow + 256)[i & 1];
    __syncthreads();
    if (i < 128 * QPART) {
        const unsigned k = i / QPART;
        const auto* row = a.kv + size_t(sel[k]) * kKvRow;
        const auto* scale = reinterpret_cast<const float*>(row + kKScaleOffset);
        const float k0 = scale[0], k1 = scale[1];
        int da[NH] = {}, db[NH] = {};
#pragma unroll 1
        for (unsigned j = 0; j < 8; j += QPART) {
            const unsigned v = j + (i % QPART);
            uint4 lo = load_u4(row, v), hi = load_u4(row, v + 8);
#pragma unroll
            for (unsigned h = 0; h < NH; h++) {
                da[h] = dot16(lo, tile.phase.query[16 * h + v], da[h]);
                db[h] = dot16(hi, tile.phase.query[16 * h + 8 + v], db[h]);
            }
        }
#pragma unroll
        for (unsigned h = 0; h < NH; h++) {
            if constexpr (QPART == 2) {
                da[h] += __shfl_xor(da[h], 1, 64);
                db[h] += __shfl_xor(db[h], 1, 64);
            }
            if (i % QPART == 0)
                prob[128 * h + k] =
                    (float(da[h]) * (tile.qs[2 * h] * k0) + float(db[h]) * (tile.qs[2 * h + 1] * k1)) * 0.0625f;
        }
    }
    __syncthreads();
    // Combining the maxima is exact for finite inputs.
    // Two 64-key reductions per head preserve the reference summation order.
#pragma unroll
    for (unsigned u = 0; u < NH; u += 4) {
        unsigned h = w + u;
        if (h < NH) {
            float* lp = prob + 128 * h + l;
            float x = lp[0], y = lp[64], m = fmaxf(x, y);
#pragma unroll
            for (unsigned o = 32; o; o >>= 1)
                m = fmaxf(m, __shfl_xor(m, o, 64));
            float a0 = expf(x - m), a1 = expf(y - m);
            lp[0] = a0;
            lp[64] = a1;
#pragma unroll
            for (unsigned o = 32; o; o >>= 1) {
                a0 += __shfl_xor(a0, o, 64);
                a1 += __shfl_xor(a1, o, 64);
            }
            if (!l) {
                float* stat = a.stat + ((t * 16 + c) * NH + h) * 2;
                stat[0] = m;
                stat[1] = a0 + a1;
            }
        }
    }
    __syncthreads();
#pragma unroll 1
    for (unsigned base = 0; base < NH; base += HEADS) {
        float acc[HEADS][4] = {};
#pragma unroll 1
        for (unsigned first = 0; first < 128; first += 4 * FLY) {
            unsigned bits[FLY];
            float vs[FLY];
#pragma unroll
            for (unsigned j = 0; j < FLY; j++) {
                unsigned pos = __builtin_amdgcn_readlane(myrow, first / 4 + j);
                const auto* row = a.kv + size_t(pos) * kKvRow;
                bits[j] = load_value4(row, l);
                vs[j] = __shfl(myscale, first / 4 + j, 32);
            }
#pragma unroll
            for (unsigned j = 0; j < FLY; j++) {
                float value[4];
#pragma unroll
                for (unsigned d = 0; d < 4; d++)
                    value[d] = float(int8_t(bits[j] >> (8 * d))) * vs[j];
#pragma unroll
                for (unsigned h = 0; h < HEADS; h++)
                    if (base + h < NH) {
                        const float p = prob[128 * (base + h) + first + w + 4 * j];
#pragma unroll
                        for (unsigned d = 0; d < 4; d++)
                            acc[h][d] += p * value[d];
                    }
            }
        }
#pragma unroll
        for (unsigned h = 0; h < HEADS; h++)
            if (base + h < NH)
#pragma unroll
                for (unsigned d = 0; d < 4; d++)
                    tile.phase.sum[(w * HEADS + h) * 256 + l * 4 + d] = acc[h][d];
        __syncthreads();
#pragma unroll
        for (unsigned h = 0; h < HEADS; h++)
            if (base + h < NH) {
                float o = 0;
#pragma unroll
                for (unsigned v = 0; v < 4; v++)
                    o += tile.phase.sum[(v * HEADS + h) * 256 + i];
                a.part[((t * 16 + c) * NH + base + h) * 256 + i] = o;
            }
        __syncthreads();
    }
}
} // namespace
extern "C" __global__ __launch_bounds__(256, 6) void vj_m5n_full_chunk(const AttnChunkLanesKA) {
    __shared__ Tile tile;
    const auto* k = VJ_KERNARG(AttnChunkLanesKA);
    auto a = *(const m5n::AttnChunkArgs*)&k->a;
    const RowAt r = row_at(*(const LaneRows*)&k->rows, blockIdx.x);
    a.kv += size_t(r.lane) * k->rows.lane_rows * m5n::kKvRow;
    if (a.nh == 6)
        chunk<6>(tile, a);
    else
        chunk<5>(tile, a);
}
