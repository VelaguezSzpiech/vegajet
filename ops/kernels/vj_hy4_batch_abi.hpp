// SPDX-License-Identifier: AGPL-3.0-only
// Opus AC: host + device ABI of the Hy4-Flash M = 2..8 batched verify kernels
//   vj_hy4_mla_batch.hsaco          vj_hy4b_gemv (Q8), vj_hy4b_gemv_w (W4 / G3), vj_hy4b_router (BF16 / F32),
//                                   vj_hy4b_absorb_kv, vj_hy4b_attend, vj_hy4b_value_gate
//   vj_hy4_ffn_batch.hsaco          vj_hy4b_hc
//   vj_vm_moe_iq_16_22_batch.hsaco  vj_vm_moe_iq_16_22_batch
//
// Every kernel takes the same 24 B of explicit kernargs (Args); hidden_block_count_x follows at offset 24, so the
// host dispatches them with kernarg_bytes = 24 (the value Pass-28e fixed for the VM fallback launches).
// Descriptors are built ONCE at setup, per layer, against the batch arena: value v of token m lives at
// p + m * st (p = rebased token-0 address, st = the value's byte size), the layout prefill_chunk already uses.
// So a chunk only changes Args::M and Args::pos0; nothing is uploaded per verify step except the AR epochs.
//
// Numerics contract: for every token m, each kernel runs the per-row / per-element operation sequence of the M = 1
// straight kernel it replaces (vj_hy4_mla_straight, vj_hy4_straight_block, vj_hy4_ffn_post_straight,
// vj_vm_moe_iq_16_22): same lane chains, same butterflies, same quantizers. Batching only changes which workgroup
// computes a row and how many tokens reuse one weight load. Exceptions are listed in SUMMARY.md.
#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP__)
#define VJB_HD __host__ __device__ __forceinline__
#else
#define VJB_HD inline
#endif

namespace vegajet::hy4b {

constexpr uint32_t kMaxM = 8u;           // tokens per launch (verify width B + 1 <= 8 at B = 6..7)
constexpr uint32_t kGemvThreads = 1024u; // vj_hy4b_gemv: one WG per CU, 16 waves, LDS <= 60 KiB
constexpr uint32_t kThreads = 256u;      // every other kernel

struct alignas(8) Args {
    uint64_t desc;    // this launch's descriptor (device VA)
    uint32_t M;       // tokens in the chunk, 1..8
    uint32_t pos0;    // position of token 0 (token m sits at pos0 + m)
    uint64_t status;  // IoBlock::status (bit 0 refused, bit 1 timeout)
};
static_assert(sizeof(Args) == 24 && offsetof(Args, status) == 16, "batch kernarg ABI: hidden args at +24");

// ---- vj_hy4b_gemv ----------------------------------------------------------------------------------------------
// Up to kMaxJobs independent GEMVs in one launch. Job j owns workgroups [wg0, wg1); its rows go to its half-waves
// (Q8/W4/G3) or waves (BF16/F32 router rows) round-robin, and every row is computed for all M tokens from ONE
// weight load. The job's activation is staged once per workgroup in LDS for all M tokens.
enum Fmt : uint32_t {
    kQ8Half = 0,   // Q8_0 codes + f16 scale planes, lane = 16-element half-block (vj_hy4_straight / post Tile K=0)
    kQ8Block = 1,  // same image, lane = 32-element block (vj_hy4_mla_straight mat<8>)
    kW4 = 2,       // VJ_Q4_DOT8 nibble plane + f16 scale plane (mat<4> / Tile K=1: identical integer dots)
    kG3 = 3,       // VJ_G3_S32 12 B code blocks + f16 scale plane (mat<3>, PW-OM1 3-bit)
    kBf16 = 4,     // BF16 rows, F32 activation, wave per row (vj_hy4_straight logits, Bf16Weights)
    kF32 = 5,      // F32 rows, F32 activation, wave per row (logits FP32 fallback)
    kQ8Key = 6,    // Q8_0, one row per 256 threads: thread t < 2 nb owns half-block t, block_sum (MLA key(), p10)
};
enum Stage : uint32_t {
    kStageQ8 = 0,      // xa = int8 codes [cols], xb = f32 scales [cols/32] (producer already quantized)
    kStageQuant = 1,   // xa = f32 [cols] -> QuantizeF32 (scale mx/127.f, inverse fallback): vj_hy4_ffn_post_straight quant
    kStageRmsQ = 2,    // xa = f32 [1024], xb = gamma (shared) -> RMS + q8x4 (vj_hy4_mla_straight qstage, attn_q_a_norm)
    kStageSwiglu = 3,  // xa = gate f32 [512], xb = up f32 [512] -> silu(g)*u -> quant_code (vj_hy4_straight act_stage)
    kStageF32 = 4,     // xa = f32 [cols], staged in 1024-column chunks (router rows only)
};
struct alignas(16) GemvJob {  // 96 B
    uint64_t w, s, out, bias;  // weight plane, scale plane, FP32 out (token 0), per-row bias (router) or 0
    uint64_t xa, xb;           // stage inputs (see Stage)
    uint32_t rows, cols, fmt, stage;
    uint32_t out_st, xa_st, xb_st, wg0;  // per-token byte strides; first workgroup
    uint32_t wg1;                        // one past the last workgroup
    float eps;                           // kStageRmsQ epsilon
    uint32_t reserved[2];
};
static_assert(sizeof(GemvJob) == 96, "GemvJob ABI");
constexpr uint32_t kMaxJobs = 6u;
struct alignas(16) GemvDesc {
    uint32_t njobs, grid, reserved[2];
    GemvJob job[kMaxJobs];
};
static_assert(sizeof(GemvDesc) == 16 + 96 * kMaxJobs, "GemvDesc ABI");
// LDS budget of the gemv kernel: codes [M][cols] + scales [M][cols/32] + zero terms [M][cols/32] (W4/G3 offset).
constexpr uint32_t kGemvMaxCols = 5632u;  // attn_output width at h = 22 (22 x 256)
VJB_HD bool gemv_job_fits(uint32_t cols, uint32_t fmt, uint32_t stage) {
    if (fmt == kBf16 || fmt == kF32) return stage == kStageF32 && cols % 1024u == 0u && cols <= 12288u;
    if (cols == 0u || cols % 32u != 0u || cols > kGemvMaxCols) return false;
    if (fmt == kQ8Key && (stage != kStageQ8 || cols > 4096u)) return false;
    if (fmt > kQ8Key) return false;
    if (stage == kStageRmsQ) return cols == 1024u;
    if (stage == kStageSwiglu) return cols == 512u;
    if (stage == kStageQuant) return true;  // any cols % 32: half-waves hold whole 32-blocks in every pass
    return stage == kStageQ8;
}

// ---- vj_hy4b_absorb_kv ------------------------------------------------------------------------------------------
// WGs [0, 8 * heads): MlaAbsorb for all M tokens (64 latent rows per WG, one head per WG, attn_k_b read once).
// WGs [8 * heads, 8 * heads + M): token m's attn_kv_a_norm -> latent, rope(k_pe), store both into the cache at pos0+m.
struct alignas(16) AbsorbKvDesc {
    uint64_t q, out;             // MlaAbsorb ptr0 (q_nope, h x 192 f32), ptr2 (h x 512 f32)
    uint64_t wf, wq, ws;         // ptr1 FP32 rows | ptr3 Q8_0 rows (or W4 nibbles) | ptr4 W4 scales
    uint64_t kv_in, kv_gamma, kv_out;  // attn_kv_a_norm: x (512 f32), gamma, normed out (KvStoreDesc.k)
    uint64_t rk, rope_freq;      // k_pe (64 f32, roped in place = KvStoreDesc.v), inverse frequencies [32]
    uint64_t k_cache, v_cache, page_table;
    uint32_t heads, q_st, out_st, kv_in_st;
    uint32_t kv_out_st, rk_st, page_tokens;
    float kv_eps;
};
static_assert(sizeof(AbsorbKvDesc) % 16 == 0, "AbsorbKvDesc ABI");

// ---- vj_hy4b_attend -----------------------------------------------------------------------------------------------
// WG (head h, token m) = blockIdx.x = m * heads + h: vj_hy4_mla_straight attend() over tokens [0, pos0 + m] (causal),
// with the rotary query roped in-kernel (p20 QkNormRopeKv at position pos0 + m). Writes the Q8 latent in place over
// the absorbed query of (m, h), exactly where value_gate reads it at M = 1.
struct alignas(16) AttendDesc {
    uint64_t query, rot, latent, rot_key, sinks, rope_freq;
    uint32_t heads, q_st, r_st, window;
    float scale;
    uint32_t reserved[3];
};
static_assert(sizeof(AttendDesc) % 16 == 0, "AttendDesc ABI");

// ---- vj_hy4b_value_gate -------------------------------------------------------------------------------------------
// WG w < 8 * heads: 32 output rows of attn_v_b (loaded once) for all M tokens, times sigmoid(gate), Q8 out
// (LatentAttention value projection + GatedNorm GateOnly, as vj_hy4_mla_straight value_gate()).
struct alignas(16) ValueGateDesc {
    uint64_t query, value_proj, gate, q8, s8;
    uint32_t heads, enc, q_st, gate_st;
    uint32_t q8_st, s8_st, reserved[2];
};
static_assert(sizeof(ValueGateDesc) % 16 == 0, "ValueGateDesc ABI");

// ---- vj_hy4b_hc -----------------------------------------------------------------------------------------------------
// HC bridge: [post stage: M WGs] [mix stage: 96 (MLA) or 192 (FFN) WGs] [norm stage: M WGs]. A stage waits only on
// the stage before it (bounded GLC poll of a counter), so in-order WG placement makes it deadlock-free. Either half
// may be absent (an Engram launch between FFN-post and the next MLA splits the bridge).
enum HcVariant : uint32_t { kHcNone = 0, kHcMla = 1, kHcFfn = 2 };
struct alignas(16) HcPost {   // PostNormHcPost (MLA) / ResidualPostNormHcPost (FFN, x = mu, add = sd)
    uint64_t x, add, gamma, hc, mixes, wsc, wbias;  // HcPost ptr0 = hc, ptr2 = mixes, ptr3 = wbias, ptr4 = wsc
    uint32_t x_st, add_st, hc_st, mixes_st;
    float eps, hc_eps, aux_f;  // PostNormInputs.eps, HcPost.eps, HcPost.aux0 as float
    uint32_t variant;
};
struct alignas(16) HcPre {    // HcNorm(HcFlat) + GemvF32 8 x 12288 + HcReduce(HcIndependent) + RmsF32 -> Q8 (+F32)
    uint64_t hc, mixw, mixb, mixes, red_scale, red_bias, gamma, y, q8, s8;
    uint32_t hc_st, mixes_st, y_st, q8_st;
    uint32_t s8_st, variant;
    float hc_eps, red_eps, rms_eps;  // HcNorm eps (p0), HcReduce eps (p4), RmsF32 eps (p6)
    uint32_t reserved[3];
};
struct alignas(16) HcDesc {
    HcPost post;
    HcPre pre;
    uint64_t sync;      // 3 u32 counters (zeroed by setup / at sequence reset; self-resetting)
    uint64_t partials;  // f32 scratch [kMaxM][9 * 192]
};
constexpr uint32_t kHcMixWgsMla = 96u, kHcMixWgsFfn = 192u, kHcPartStride = 9u * 192u;

// ---- vj_vm_moe_iq_16_22_batch -----------------------------------------------------------------------------------
// route (sigmoid top-16 of 512, every WG redundantly) -> expert dedup over all M tokens -> IQ2_XXS gate + up +
// clamped SwiGLU (one weight read per unique expert, dotted with every token that routed to it) -> IQ2_S down
// (same) -> MoeExpertCombine of each token by the last workgroup that completes it. One launch per layer.
struct alignas(16) MoeBatchDesc {
    uint64_t g_sc, g_sg, g_ix, u_sc, u_sg, u_ix, d_sc, d_sg, d_ix;  // expert-0 planes
    uint64_t g_ss, g_gs, g_is, u_ss, u_gs, u_is, d_ss, d_gs, d_is;  // per-expert plane strides (bytes)
    uint64_t logits, bias, ids, wts;  // router logits [512] (token stride), score bias [512], ids / weights out [16]
    uint64_t x, ea, ed, lm;           // latent u [cols], SwiGLU out [k][rows], down out [k][drows], combine out
    uint64_t sync;                    // u32 done[128] | ack[128] | tok[8] (zeroed by setup; self-resetting)
    uint32_t rows, cols, drows, k;    // 512, 1536, 1536, 16
    uint32_t experts, aflags, route_flags, logits_st;
    uint32_t ids_st, wts_st, x_st, ea_st;
    uint32_t ed_st, lm_st;
    float aeps, route_eps;
};
static_assert(sizeof(MoeBatchDesc) % 16 == 0, "MoeBatchDesc ABI");
constexpr uint32_t kMoeMaxUnique = kMaxM * 16u;    // 128
constexpr uint32_t kMoeMaxExperts = 512u;          // the router's expert count
constexpr uint32_t kMoeDedupWords = kMoeMaxExperts / 32u; // 16: the dedup's 512-bit expert bitmap
constexpr uint32_t kMoeSyncBytes = (2u * kMoeMaxUnique + kMaxM) * 4u;

// ---- shared index math (also compiled into the host test, test/hy4b_host.cpp) ------------------------------------
// floor(wv * units / W) in 32-bit arithmetic (mq::range_bound of vj_vm_moe_iq.hip), W = parts
VJB_HD uint32_t range_bound(uint32_t units, uint32_t parts, uint32_t wv) {
    const uint32_t a = units / parts, b = units - a * parts;
    return wv * a + (wv * b) / parts;
}
// Causal length of token m: it attends to cache rows [window_start, pos0 + m] (vj_vm_math window_start semantics).
VJB_HD uint32_t causal_tokens(uint32_t pos0, uint32_t m) { return pos0 + m + 1u; }

// Expert dedup over M tokens x k selections, first-occurrence order (token-major, then selection order).
// uniq[u] = expert id, mask[u] = bit m set iff token m selected it, slot[u] = 4 bits per token: its selection index.
// Returns the number of unique experts. Deterministic: every workgroup derives the identical table.
// Reference implementation: the kernel derives the same table with dedup_parallel() (below), and the host test
// asserts row-for-row equivalence of the two, so this stays the specification.
VJB_HD uint32_t dedup_experts(const uint32_t* ids, uint32_t M, uint32_t k, uint32_t* uniq, uint32_t* mask,
                              uint32_t* slot) {
    uint32_t n = 0;
    for (uint32_t t = 0; t < M * k; ++t) {
        const uint32_t e = ids[t];
        uint32_t u = 0;
        while (u < n && uniq[u] != e) ++u;
        if (u == n) { uniq[n] = e; mask[n] = 0u; slot[n] = 0u; ++n; }
        const uint32_t m = t / k, j = t - m * k;
        mask[u] |= 1u << m;
        slot[u] = (slot[u] & ~(15u << (4u * m))) | (j << (4u * m));
    }
    return n;
}

// The same dedup in deterministic ASCENDING expert order, from a kMoeDedupWords-word bitmap. Rows therefore
// carry a different order than dedup_experts, and a different value in no other way: every consumer of the
// table (gu_unit, stage_ea, down_unit, the phase-3 combine) reaches an expert only through
// (uniq[u], mask[u], slot[u]) and writes / reads ea[m][slot] and ed[m][slot], so the row order decides which
// workgroup runs which unit and nothing else. Host reference for the kernel's dedup_parallel().
VJB_HD uint32_t dedup_experts_ascending(const uint32_t* ids, uint32_t M, uint32_t k, uint32_t experts,
                                        uint32_t* uniq, uint32_t* mask, uint32_t* slot) {
    uint32_t bm[kMoeDedupWords];
    for (uint32_t w = 0; w < kMoeDedupWords; ++w) bm[w] = 0u;
    for (uint32_t t = 0; t < M * k; ++t) {
        if (ids[t] >= experts) return 0u;  // out-of-range expert id: uniform refusal, as the kernel does
        bm[ids[t] >> 5u] |= 1u << (ids[t] & 31u);
    }
    uint32_t n = 0;
    for (uint32_t u = 0; u < kMoeMaxUnique; ++u) { mask[u] = 0u; slot[u] = 0u; }
    for (uint32_t e = 0; e < experts; ++e)
        if ((bm[e >> 5u] >> (e & 31u)) & 1u) uniq[n++] = e;
    for (uint32_t t = 0; t < M * k; ++t) {
        const uint32_t e = ids[t];
        uint32_t u = 0;
        for (uint32_t q = 0; q < (e >> 5u); ++q) u += static_cast<uint32_t>(__builtin_popcount(bm[q]));
        u += static_cast<uint32_t>(__builtin_popcount(bm[e >> 5u] & ((1u << (e & 31u)) - 1u)));
        const uint32_t m = t / k, j = t - m * k;
        mask[u] |= 1u << m;
        slot[u] |= j << (4u * m);  // the field is still 0: one selection per (expert, token)
    }
    return n;
}

}  // namespace vegajet::hy4b
