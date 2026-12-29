// SPDX-License-Identifier: AGPL-3.0-only
// Arguments of the plain step kernels (ops/kernels/vj_hy41_step.hip) that are not part of the contract in hy41_layout.hpp.
#pragma once
#include "core/hy41_layout.hpp"

namespace vegajet::hy41 {
constexpr float kEngramEps = 1.1920929e-07f;
struct ActKA { uint64_t g, v, z; uint32_t n, pad; };
// Same 32 bytes as dsexp::SlotDesc: what the expert kernels of the other lanes take.
struct ExpertSlot { uint64_t gate, up, down; uint32_t inter; float weight; };
static_assert(sizeof(ExpertSlot) == 32);
struct TopkKA {
    uint64_t logits, bias, ids, w, slots;       // slots 0 or ExpertSlot[M][16]
    uint64_t gate, up, down;                    // expert 0 of this card's shares
    uint32_t gate_stride, up_stride, down_stride;
    float scale;
};
struct QueryNormKA { uint64_t qa, kv, qa_norm, kv_norm, rope, cache, qr; uint32_t pos, sparse; };   // rope f32[M][32][2] cos, sin
struct AbsorbKA { uint64_t q, k_b, rope, qh; uint32_t nh, pad; };
struct AttendKA { uint64_t qh, cache, sinks, lat, sel; uint32_t pos, nh, sparse, pad; };   // sel: tiles from IndexPickKA, 0 = every row up to pos
// Index scan from position 2048 on: score[b] = sum_j w[j] / sqrt(2048) * relu(iq[j] . key[b]) for the n pools before the own one, 511 best.
struct IndexQueryKA { uint64_t iq, rope; };                                       // turns the last 64 of each of the 16 heads, in place
struct IndexScoreKA { uint64_t iq, w, keys, score; uint32_t n, pad; };            // grid ceil(n / 256)
struct IndexPickKA { uint64_t score, sel; uint32_t n, own; };                     // sel u32[512]: pools ascending, the own one last
struct ValuesKA { uint64_t lat, v_b, gate, o; uint32_t nh, pad; };
struct IndexStoreKA { uint64_t ik, k_norm, value, gate, ape, c_norm, pool_rope, raw, keys; uint32_t pos, pad; uint64_t screen = 0, reset_sync = 0; };
struct EngramKA { uint64_t rows, norm, rn, kv, kv_b, gate, scale, gamma, streams; };
struct BeginKA { uint64_t embedding, streams; };
struct ArgmaxKA { uint64_t logits, best; uint32_t n, first; };   // best [M]{f32 value, u32 id}
struct CopyKA { uint64_t dst, src, words; };
}  // namespace vegajet::hy41
