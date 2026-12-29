// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash one-row Q8_0 products, one matrix row per lane ("q8s"): packed layout, launch arguments, plan and address proof.
//
// Packed layout: tiles of 64 matrix rows, a tile is cols/64 records, a record is 64 columns of the 64 rows (4352 bytes):
//   u32 scales[64]        lane r: FP16 scale of columns 0..31 (low half) and 32..63 (high half) of row r
//   int8 q[4][64][16]     step p, lane r: columns 16p .. 16p+15 of row r
// Same bytes as the GGUF rows, only reordered. rows are padded with zero rows to a multiple of 64; cols is a multiple of 64.
// One workgroup computes one tile, its G waves share the records. No sum over lanes, activations come through scalar loads.
#pragma once
#include <stdint.h>
#if defined(__HIP__) || defined(__CUDACC__)
#define VJ_Q8S_FN __host__ __device__ __forceinline__
#else
#define VJ_Q8S_FN inline
#endif

namespace vegajet::hy41 {
constexpr uint32_t kQ8sAbi = 0x53385131u, kQ8sMaxSeg = 4u, kQ8sMaxWaves = 16u, kQ8sMaxSplit = 7u;
constexpr uint32_t kQ8sRows = 64u, kQ8sCols = 64u, kQ8sRec = 4352u;
enum Q8sMode : uint32_t {
    kQ8sStore = 0u,   // y[r] = W x
    kQ8sAdd = 1u,     // y[r] += W x
    kQ8sSwiGlu = 2u,  // rows alternate gate, up: y[r] = silu(W[2r] x) * (W[2r+1] x), 32 outputs per tile
};
struct alignas(8) Q8sSeg {
    uint64_t w, x, y;
    uint32_t abi;      // kQ8sAbi; here, so that the check costs no extra trip to memory
    uint32_t rows;     // outputs (the padding of the last tile is not stored)
    uint32_t recs;     // cols / 64
    uint32_t q, rem;   // records of wave j: q + (j < rem), from j*q + min(j, rem)
    uint32_t x_shift;  // tile t takes activation vector t >> x_shift (31: one vector for all)
    uint32_t x_step;   // floats from one activation vector to the next
    uint32_t y_step;   // floats from the outputs of one activation vector to those of the next
    uint32_t mode, pad;
};
static_assert(sizeof(Q8sSeg) == 64);
// Head and matrices are fetched as whole vectors: one memory trip for one matrix, two for several.
struct alignas(8) Q8sArgs {
    uint32_t nseg, pad0;
    uint32_t wg_end[kQ8sMaxSeg];  // first group after matrix i; unused ones 0xffffffff
    uint64_t tmp;                 // split forms only: q8s_tmp_bytes(tiles) of card memory, zeroed once before the first launch
    Q8sSeg s[kQ8sMaxSeg];
};
static_assert(sizeof(Q8sArgs) == 288);

VJ_Q8S_FN uint32_t q8s_first(uint32_t j, uint32_t q, uint32_t rem) { return j * q + (j < rem ? j : rem); }
VJ_Q8S_FN uint32_t q8s_count(uint32_t j, uint32_t q, uint32_t rem) { return q + (j < rem ? 1u : 0u); }
// Split forms: S groups share a tile. Scratch of one tile: u32 groups done (0 between launches), from byte 256 on f32 parts[S][64].
constexpr uint32_t kQ8sTmp = 2048u;
VJ_Q8S_FN uint32_t q8s_tmp_part(uint32_t part, uint32_t lane) { return 256u + part * 256u + lane * 4u; }
VJ_Q8S_FN uint32_t q8s_outs(uint32_t mode) { return mode == kQ8sSwiGlu ? 32u : 64u; }
}  // namespace vegajet::hy41

#if !defined(__HIP__)
#include <vector>
namespace vegajet::hy41 {
struct Q8sMat {
    uint32_t rows, cols;            // matrix rows (kQ8sSwiGlu: gate + up)
    uint32_t mode = kQ8sStore;
    uint32_t rows_per_x = 0;        // 0: one activation vector; else a power of two times 64
    uint32_t x_step = 0, y_step = 0;
    uint64_t w = 0, x = 0, y = 0;
};
inline uint32_t q8s_tiles(const Q8sMat& m) { return (m.rows + 63u) / 64u; }
inline uint64_t q8s_bytes(const Q8sMat& m) { return uint64_t(q8s_tiles(m)) * (m.cols / 64u) * kQ8sRec; }

// raw: GGUF Q8_0 rows (blocks of a 2-byte scale and 32 int8)
inline void q8s_pack(uint8_t* dst, const uint8_t* raw, uint32_t rows, uint32_t cols) {
    const uint32_t recs = cols / 64u, rb = cols / 32u * 34u;
    for (uint32_t t = 0; t < (rows + 63u) / 64u; ++t)
        for (uint32_t c = 0; c < recs; ++c) {
            uint8_t* d = dst + (uint64_t(t) * recs + c) * kQ8sRec;
            for (uint32_t l = 0; l < 64u; ++l) {
                const uint8_t* b = t * 64u + l < rows ? raw + uint64_t(t * 64u + l) * rb + c * 68u : nullptr;
                for (uint32_t h = 0; h < 2u; ++h)
                    for (uint32_t k = 0; k < 34u; ++k) {
                        const uint8_t v = b ? b[h * 34u + k] : uint8_t(0);
                        if (k < 2u) d[l * 4u + h * 2u + k] = v;
                        else d[256u + (h * 2u + (k - 2u) / 16u) * 1024u + l * 16u + (k - 2u) % 16u] = v;
                    }
            }
        }
}
inline uint64_t q8s_tmp_bytes(uint32_t tiles) { return uint64_t(tiles) * kQ8sTmp; }
// waves: per tile. A split form plans and proves with waves * S and launches groups * S.
inline bool q8s_plan(const std::vector<Q8sMat>& ms, uint32_t waves, Q8sArgs& a, uint32_t& groups) {
    a = {};
    if (ms.empty() || ms.size() > kQ8sMaxSeg || !waves || waves > kQ8sMaxWaves * kQ8sMaxSplit) return false;
    uint32_t wg = 0, i = 0;
    for (const auto& m : ms) {
        if (!m.rows || !m.cols || m.cols % 64u || (m.mode == kQ8sSwiGlu && (m.rows % 2u || waves < 2u))) return false;  // gate and up meet in local memory
        Q8sSeg& s = a.s[i++];
        s.abi = kQ8sAbi, s.w = m.w, s.x = m.x, s.y = m.y;
        a.wg_end[i - 1u] = wg += q8s_tiles(m);
        s.rows = m.mode == kQ8sSwiGlu ? m.rows / 2u : m.rows;
        s.recs = m.cols / 64u;
        s.q = s.recs / waves, s.rem = s.recs % waves;
        s.x_shift = 31u;
        if (m.rows_per_x) {
            const uint32_t t = m.rows_per_x / 64u;
            if (m.rows_per_x % 64u || (t & (t - 1u)) || m.mode == kQ8sSwiGlu) return false;
            s.x_shift = uint32_t(__builtin_ctz(t));
            s.x_step = m.x_step, s.y_step = m.y_step;
        }
        s.mode = m.mode;
    }
    for (uint32_t k = i; k < kQ8sMaxSeg; ++k) a.wg_end[k] = 0xffffffffu;
    a.nseg = i, groups = wg;
    return true;
}
// Sizes of the buffers a matrix may touch, in bytes.
struct Q8sSizes { uint64_t w, x, y; };
// Walks every wave of every group with the kernel's arithmetic: each record read once, each output written once, nothing outside.
inline bool q8s_prove(const Q8sArgs& a, uint32_t groups, uint32_t waves, const std::vector<Q8sSizes>& z) {
    std::vector<std::vector<uint8_t>> seen(a.nseg), wrote(a.nseg);
    for (uint32_t i = 0; i < a.nseg; ++i) seen[i].resize(z[i].w / kQ8sRec), wrote[i].resize(z[i].y / 4u);
    std::vector<uint32_t> n_out(a.nseg);
    for (uint32_t g = 0; g < groups; ++g) {
        uint32_t i = 0;
        while (i + 1u < a.nseg && g >= a.wg_end[i]) ++i;
        const Q8sSeg& s = a.s[i];
        if (g >= a.wg_end[i]) return false;
        const uint32_t t = g - (i ? a.wg_end[i - 1] : 0u), v = t >> s.x_shift, in = t - (v << s.x_shift);
        for (uint32_t j = 0; j < waves; ++j) {
            const uint32_t f = q8s_first(j, s.q, s.rem), n = q8s_count(j, s.q, s.rem);
            for (uint32_t r = f; r < f + n; ++r) {
                const uint64_t at = uint64_t(t) * s.recs + r;
                if (r >= s.recs || at >= seen[i].size() || seen[i][at]++) return false;
                if ((uint64_t(v) * s.x_step + (r + 1u) * 64u) * 4u > z[i].x) return false;
            }
        }
        const uint32_t outs = q8s_outs(s.mode);
        for (uint32_t l = 0; l < outs; ++l) {
            if (t * outs + l >= s.rows) continue;
            const uint64_t at = uint64_t(v) * s.y_step + in * outs + l;
            if (at >= wrote[i].size() || wrote[i][at]++) return false;
            ++n_out[i];
        }
    }
    for (uint32_t i = 0; i < a.nseg; ++i) {
        if (n_out[i] != a.s[i].rows) return false;
        for (auto c : seen[i]) if (c != 1) return false;
    }
    return true;
}
}  // namespace vegajet::hy41
#endif
