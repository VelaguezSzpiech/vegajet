// SPDX-License-Identifier: AGPL-3.0-only
// vj_dspark_shortlist_argmax.hip -- 32,768-token-shortlist LM-head tropical argmax for the DSpark DRAFTER
// (DeepSeek-V4.1-Flash-1214, 3x MI50 / gfx906, wave64).
//
// WHAT THIS IS
//   A clean extension of `w6-dspark-m6/vj_verify_tropical_argmax_tp3.hip`: the same
//   fused weight-major shard GEMV + (max, argmax) reduction + 8-byte BAR0 mailbox publication, but the shard it
//   streams is the DRAFTER's 32,768-token shortlist instead of all 129,280 vocab rows, and the published argmax
//   word carries the GLOBAL token id obtained through `rowmap[]` (local shard row -> shortlist entry -> global id).
//
//   Nothing about the verifier changes.  `vj_verify_resolve_accept()` in w6 takes the u64 max over the 3 shard
//   words of a token, `tropical_id()` of that word is a global id in [0,129280), and the greedy accept compares it
//   with `dctl->ids[k+1]`.  Because this kernel publishes the same (order-preserving float key, ~global_id) word,
//   w6's acceptance logic and its losslessness argument are untouched -- the draft is only a *proposer*, and it is
//   still verified against the full 129,280-vocabulary target.  A draft token that is outside the shortlist simply
//   cannot be proposed, so it can never be accepted; see REPORT.md for the measured coverage that bounds that.
//
// THE TWO ENTRY POINTS (both 256 threads = 4 waves, one shard row per wave, 4 rows per block)
//   vj_dspark_shortlist_gemv_bf16_m6    FUSED=false  logits[m][row] = x[m] . W[row]   (rows = this rank's shortlist
//                                       rows; the caller still adds the Markov bias for that row before argmax)
//   vj_dspark_shortlist_argmax_bf16_m6  FUSED=true   the same dots reduced to ONE u64 per token, Gumbel option for
//                                       sampling (inv_t > 0), published to all 3 ranks' mailboxes ([kMaxM][3]).
//   `vj_wm_swiglu_route`, `vj_wm_union_gemv_fp4_m6`, `vj_verify_resolve_accept` are unchanged and still used as-is.
//
// WHY THE INDIRECTION IS EXACTLY ONE 32-BIT LOAD PER ROW
//   The shortlist is written sorted, and the 3 TP shards are contiguous position ranges of that sorted list
//   (offsets 0 / 10923 / 21846 from `dspark_shortlist_32k.bin`), so rank r's local row `row` is shortlist position
//   `r*pos_base + row`.  It is still done through `rowmap[row]` (not `slist[pos0+row]`) so an arbitrary per-rank row
//   permutation -- e.g. grouping shortlist rows by expert/quant block for a later kernel -- needs no kernel change.
//   Packing with the GLOBAL id (never the local row) is mandatory: `tropical_max` breaks ties on the id with
//   `0xffffffff - gid`, so a local row index would silently change which token wins a tie on a different rank.
//
// RESOURCE GATES (compile-only, gfx906, verified by ./build.sh + audit_hsaco.py)
//   .text <= 24,576 B, VGPR <= 64, 0 scratch bytes, 0 VGPR/SGPR spills, and zero of
//   `lds_dword` (no ds_*_b32 in the x-tile path: it is staged and read as 128-bit), `s_bfe_i64`,
//   `buffer_wbinvl1` (see the memory-ordering note below).
//
// MEMORY ORDERING WITHOUT A FENCE INSTRUCTION
//   `__threadfence()` / `__threadfence_system()` / acquire atomics / ACQ_REL atomics all emit
//   `buffer_wbinvl1_vol` on gfx906, which the gate forbids.  The publication path therefore uses only:
//     * `__hip_atomic_store(..., __ATOMIC_RELEASE, SCOPE_AGENT)`   for the per-block partials (no wbinvl),
//     * `__hip_atomic_fetch_add(..., __ATOMIC_RELAXED, SCOPE_AGENT)` for the last-block-done counter,
//     * `__hip_atomic_load(..., __ATOMIC_RELAXED, SCOPE_AGENT)`    which lowers to `global_load ... glc`, i.e. it
//       bypasses the non-coherent L1 (so it cannot read a stale partial) and needs no invalidate,
//     * `__hip_atomic_store(..., __ATOMIC_RELEASE, SCOPE_SYSTEM)`  for the cross-GPU BAR0 mailbox words.
//   Release-store + glc-load gives the same visibility a fence would, for these single-word handoffs.
//
// NOT executed on hardware by this work item: validated by CPU emulation (emu/hip/hip_runtime.h) only.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "vj_dspark_common.h"   // w6's shared primitives: pack_tropical / tropical_max / bf16_to_f32 / uniform_open01.
                                // Build with -I../w6-dspark-m6 so the BAR0 word encoding has ONE definition.

using namespace vjd;

// ============================================================================================================
// ABI: byte-identical to `struct VerifyCtl` in w6's vj_verify_tropical_argmax_tp3.hip, so the resolver, the
// draft kernel and this shortlist argmax all read/write the same control block.  Fields this kernel touches are
// `done`, `status` and `m`; the rest is carried so the struct offsets cannot drift.
// ============================================================================================================
struct ShortlistVerifyCtl {
    uint32_t done;              // last-block-done counter of the argmax kernel (multi-block reduction)
    uint32_t status;            // bit0 mailbox timeout, bit1 M out of range, bit2 shortlist rowmap truncated
    uint32_t m;                 // verifier width used (1 + n_keep)
    uint32_t n_acc;             // written by vj_verify_resolve_accept
    uint32_t n_emit;            // written by vj_verify_resolve_accept
    uint32_t emitted[kMaxM];
    uint32_t target[kMaxM];
    uint32_t pad[2];
};
static_assert(sizeof(ShortlistVerifyCtl) == 76, "must match w6 VerifyCtl layout");

struct ShortlistHeadArgs {
    const uint16_t*  w;         // [n_rows, D] bf16 -- this rank's shortlist rows of the LM head, row-major
    const float*     x;         // [M, D] fp32 final-norm output (replicated on every rank)
    const uint32_t*  rowmap;    // [n_rows] local row -> GLOBAL token id (a slice of dspark_shortlist_32k.bin)
    float*           logits;    // [M, n_rows] (FUSED=false only)
    uint64_t*        partial;   // [gridDim.x, kMaxM] (FUSED=true only)
    uint64_t*        mail[3];   // per DESTINATION rank [kMaxM][3] -- identical words to w6's verifier mailbox
    ShortlistVerifyCtl* vctl;
    const DraftCtl*  dctl;      // M = 1 + dctl->n_keep when non-null, else M_fixed
    uint32_t M_fixed, D, n_rows, rank, seed;
    float    inv_t;             // > 0 => Gumbel-max sampling, 0 => greedy argmax
};

namespace {

__device__ __forceinline__ float wave_sum(float v) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}
__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int o) {
    const uint32_t lo = __shfl_xor(static_cast<uint32_t>(v), o, 64);
    const uint32_t hi = __shfl_xor(static_cast<uint32_t>(v >> 32), o, 64);
    return (static_cast<uint64_t>(hi) << 32) | lo;
}
__device__ __forceinline__ uint64_t wave_max_u64(uint64_t v) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) v = tropical_max(v, shfl_xor_u64(v, o));
    return v;
}
// Relaxed = `global_load ... glc` (L1-bypassing, coherent), so no buffer_wbinvl1 is needed.
__device__ __forceinline__ uint64_t ld_agent(const uint64_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

constexpr uint32_t kKT = 512u;          // LDS x-tile width in K elements (D = 5120 = 10 tiles)
constexpr uint32_t kRowsPerBlock = 4u;  // 4 waves x 1 row: keeps VGPRs well under the 64 gate

template <bool FUSED>
__device__ __forceinline__ void sl_head_impl(ShortlistHeadArgs a) {
    __shared__ __attribute__((aligned(16))) float xs[kMaxM][kKT];
    __shared__ uint64_t sh_best[4][kMaxM];
    __shared__ uint64_t sh_last;   // 64-bit on purpose: keeps every LDS flag access off the dword path

    const uint32_t tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    uint32_t M = a.dctl ? 1u + a.dctl->n_keep : a.M_fixed;
    if (M > kMaxM) M = kMaxM;
    if (M == 0u) M = 1u;

    const uint32_t row = blockIdx.x * kRowsPerBlock + wave;   // this wave's shortlist row (or past the end)
    const bool     live = row < a.n_rows;

    float acc[kMaxM];
    #pragma unroll
    for (uint32_t m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

    #pragma nounroll
    for (uint32_t k0 = 0; k0 < a.D; k0 += kKT) {
        // ---- this wave's row slice: 512 bf16 = 8 per lane, one 128-bit global load
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        const uint32_t kc = k0 + lane * 8u;
        if (live && kc < a.D) wv = *reinterpret_cast<const uint4*>(a.w + static_cast<uint64_t>(row) * a.D + kc);

        // ---- stage the x tile in LDS as 128-bit stores (no ds_*_b32 anywhere in this kernel)
        #pragma unroll
        for (uint32_t j = 0; j < kMaxM * kKT / (4u * 256u); ++j) {
            const uint32_t idx = tid * 4u + 1024u * j, m = idx / kKT, c = idx % kKT;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m < M && k0 + c < a.D) v = *reinterpret_cast<const float4*>(a.x + static_cast<uint64_t>(m) * a.D + k0 + c);
            *reinterpret_cast<float4*>(&xs[m][c]) = v;
        }
        __syncthreads();

        // ---- 8 bf16 x 8 fp32 per lane, all 6 token rows
        #pragma unroll
        for (uint32_t m = 0; m < kMaxM; ++m) {
            if (m < M) {
                const float4 xa = *reinterpret_cast<const float4*>(&xs[m][lane * 8u]);
                const float4 xb = *reinterpret_cast<const float4*>(&xs[m][lane * 8u + 4u]);
                float s = acc[m];
                s = fmaf(bits_f32(wv.x << 16),         xa.x, s);
                s = fmaf(bits_f32(wv.x & 0xffff0000u), xa.y, s);
                s = fmaf(bits_f32(wv.y << 16),         xa.z, s);
                s = fmaf(bits_f32(wv.y & 0xffff0000u), xa.w, s);
                s = fmaf(bits_f32(wv.z << 16),         xb.x, s);
                s = fmaf(bits_f32(wv.z & 0xffff0000u), xb.y, s);
                s = fmaf(bits_f32(wv.w << 16),         xb.z, s);
                s = fmaf(bits_f32(wv.w & 0xffff0000u), xb.w, s);
                acc[m] = s;
            }
        }
        __syncthreads();
    }

    if (!FUSED) {
        // wave_sum() is a 64-lane shuffle, so it must be executed by the WHOLE wave: reduce first, then let lane 0
        // write.  (`live` is wave-uniform, so the branch below is safe around a wave-collective.)
        if (live) {
            #pragma unroll
            for (uint32_t m = 0; m < kMaxM; ++m) {
                if (m < M) {
                    const float v = wave_sum(acc[m]);
                    if (lane == 0u) a.logits[static_cast<uint64_t>(m) * a.n_rows + row] = v;
                }
            }
        }
        return;
    }

    // ---- shortlist indirection: local row -> global id.  One dword global load per wave row, wave-uniform.
    const uint32_t gid = live ? a.rowmap[row] : 0u;

    uint64_t best[kMaxM];
    #pragma unroll
    for (uint32_t m = 0; m < kMaxM; ++m) best[m] = 0ull;
    if (live) {
        #pragma unroll
        for (uint32_t m = 0; m < kMaxM; ++m) {
            if (m < M) {
                float v = wave_sum(acc[m]);
                if (a.inv_t > 0.0f) v = v * a.inv_t - __logf(-__logf(uniform_open01(a.seed, m, gid)));
                best[m] = pack_tropical(v, gid);   // GLOBAL id in the low half => w6's tie-break is preserved
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0; m < kMaxM; ++m) {
        const uint64_t w = wave_max_u64(best[m]);
        if (lane == 0u) sh_best[wave][m] = w;
    }
    __syncthreads();
    if (tid < M) {
        const uint64_t blk = tropical_max(tropical_max(sh_best[0][tid], sh_best[1][tid]),
                                         tropical_max(sh_best[2][tid], sh_best[3][tid]));
        __hip_atomic_store(&a.partial[static_cast<uint64_t>(blockIdx.x) * kMaxM + tid], blk,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (tid == 0u) {
        // relaxed device-scope counter: the release store above ordered the partial before this increment.
        const uint32_t old = __hip_atomic_fetch_add(&a.vctl->done, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        sh_last = (old == gridDim.x - 1u) ? 1ull : 0ull;
    }
    __syncthreads();
    if (sh_last == 0ull) return;

    // ---- last block: reduce every block's partial and publish one (key, ~global_id) word per token to 3 ranks.
    uint64_t fin[kMaxM];
    #pragma unroll
    for (uint32_t m = 0; m < kMaxM; ++m) fin[m] = 0ull;
    for (uint32_t j = tid; j < gridDim.x; j += 256u) {
        #pragma unroll
        for (uint32_t m = 0; m < kMaxM; ++m)
            if (m < M) fin[m] = tropical_max(fin[m], ld_agent(&a.partial[static_cast<uint64_t>(j) * kMaxM + m]));
    }
    #pragma unroll
    for (uint32_t m = 0; m < kMaxM; ++m) {
        const uint64_t w = wave_max_u64(fin[m]);
        if (lane == 0u) sh_best[wave][m] = w;
    }
    __syncthreads();
    if (tid < M) {
        const uint64_t word = tropical_max(tropical_max(sh_best[0][tid], sh_best[1][tid]),
                                           tropical_max(sh_best[2][tid], sh_best[3][tid]));
        #pragma unroll
        for (uint32_t q = 0; q < kTpRanks; ++q)
            __hip_atomic_store(&a.mail[q][tid * kTpRanks + a.rank], word, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (tid == 0u) { a.vctl->done = 0u; a.vctl->m = M; }
}

}  // namespace

// __launch_bounds__(threads, min blocks per CU): 4 blocks x 4 waves = 16 waves/CU on a 64-VGPR budget, which is
// what keeps the fused kernel at or under the 64-VGPR gate without spilling.  12,288 B of LDS per block also caps
// the block count at 4 (48 KB of the 64 KB LDS).
extern "C" __global__ __launch_bounds__(256, 4)
void vj_dspark_shortlist_gemv_bf16_m6(ShortlistHeadArgs a)   { sl_head_impl<false>(a); }

extern "C" __global__ __launch_bounds__(256, 4)
void vj_dspark_shortlist_argmax_bf16_m6(ShortlistHeadArgs a) { sl_head_impl<true>(a); }
