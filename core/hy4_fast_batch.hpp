// SPDX-License-Identifier: AGPL-3.0-only
// Host side of the Hy4-Flash M = 2..8 verify batch (VJ_HY4_FAST_BATCH=1). Three gated code objects carry eight
// straight-line kernels that run a whole Hy4 layer phase for 2..8 tokens in one dispatch each:
//
//   vj_hy4_mla_batch.hsaco          vj_hy4b_gemv (Q8), vj_hy4b_gemv_w (W4 / G3), vj_hy4b_router (BF16 / F32),
//                                   vj_hy4b_absorb_kv, vj_hy4b_attend, vj_hy4b_value_gate
//   vj_hy4_ffn_batch.hsaco          vj_hy4b_hc (HC bridge: post / mix / norm-Q8)
//   vj_vm_moe_iq_16_22_batch.hsaco  vj_vm_moe_iq_16_22_batch (deduped routed experts + router + combine)
//
// Every kernel takes the same 24 B of explicit kernargs (Args). hidden_block_count_x follows at offset 24 and the
// runtime writes it from the dispatch grid, so a launch passes exactly 24 kernarg bytes and nothing else.
//
// A segment is a maximal run of contiguous Hy4 program ops that one ordered list of these kernels reproduces
// exactly. Anything a recognizer does not match leaves the ops on the existing per-token hybrid path, so a
// program this file does not understand keeps its current numerics (fail closed, never guessed).
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace vegajet::hy4f {

constexpr uint32_t kMaxM = 8u;    // tokens per launch (verify width B + 1 <= 8 at B = 6..7)
constexpr uint32_t kMaxJobs = 6u; // independent GEMVs in one vj_hy4b_gemv launch
constexpr uint32_t kGemvThreads = 1024u;
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kKernargBytes = 24u; // explicit args only: gridDim.x lives at +24

// ---- launch ABI shared by all eight kernels ----------------------------------------------------------------
struct alignas(8) Args {
    uint64_t desc;   // this launch's descriptor (device VA)
    uint32_t M;      // tokens in the chunk, 1..kMaxM
    uint32_t pos0;   // position of token 0 (token m sits at pos0 + m)
    uint64_t status; // IoBlock::status (bit 0 refused, bit 1 timeout)
};
static_assert(sizeof(Args) == 24 && offsetof(Args, status) == 16, "batch kernarg ABI: hidden args at +24");

enum Fmt : uint32_t { kQ8Half = 0, kQ8Block = 1, kW4 = 2, kG3 = 3, kBf16 = 4, kF32 = 5, kQ8Key = 6 };
enum Stage : uint32_t { kStageQ8 = 0, kStageQuant = 1, kStageRmsQ = 2, kStageSwiglu = 3, kStageF32 = 4 };

// ---- vj_hy4b_gemv / vj_hy4b_gemv_w / vj_hy4b_router --------------------------------------------------------
struct alignas(16) GemvJob { // 96 B
    uint64_t w, s, out, bias; // weight plane, scale plane, FP32 out (token 0), per-row bias (router) or 0
    uint64_t xa, xb;          // stage inputs (see Stage)
    uint32_t rows, cols, fmt, stage;
    uint32_t out_st, xa_st, xb_st, wg0; // per-token byte strides; first workgroup
    uint32_t wg1;                       // one past the last workgroup
    float eps;                          // kStageRmsQ epsilon
    uint32_t reserved[2];
};
static_assert(sizeof(GemvJob) == 96, "GemvJob ABI");
struct alignas(16) GemvDesc {
    uint32_t njobs, grid, reserved[2];
    GemvJob job[kMaxJobs];
};
static_assert(sizeof(GemvDesc) == 16 + 96 * kMaxJobs, "GemvDesc ABI");
constexpr uint32_t kGemvMaxCols = 5632u; // attn_output width at h = 22 (22 x 256)
constexpr uint32_t kRouterMaxCols = 12288u;
// Rows one workgroup covers per pass: 32 half-waves for the Q8 lanes, 4 groups of 256 threads for kQ8Key, and one
// row per wave (16 waves) for the router. Workgroup counts must cover every row or the tail is never written.
constexpr uint32_t kGemvRowsPerWg = 32u;
constexpr uint32_t kQ8KeyRowsPerWg = 4u;
constexpr uint32_t kRouterRowsPerWg = 16u;

// ---- vj_hy4b_absorb_kv -------------------------------------------------------------------------------------
struct alignas(16) AbsorbKvDesc {
    uint64_t q, out;                  // MlaAbsorb ptr0 (q_nope, h x 192 f32), ptr2 (h x 512 f32)
    uint64_t wf, wq, ws;              // ptr1 FP32 rows | ptr3 Q8_0 rows (or W4 nibbles) | ptr4 W4 scales
    uint64_t kv_in, kv_gamma, kv_out; // attn_kv_a_norm: x (512 f32), gamma, normed out (KvStoreDesc.k)
    uint64_t rk, rope_freq;           // k_pe (64 f32, roped in place), inverse frequencies [32]
    uint64_t k_cache, v_cache, page_table;
    uint32_t heads, q_st, out_st, kv_in_st;
    uint32_t kv_out_st, rk_st, page_tokens;
    float kv_eps;
};
static_assert(sizeof(AbsorbKvDesc) % 16 == 0, "AbsorbKvDesc ABI");
constexpr uint32_t kAbsorbWgsPerHead = 8u;

// ---- vj_hy4b_attend ----------------------------------------------------------------------------------------
struct alignas(16) AttendDesc {
    uint64_t query, rot, latent, rot_key, sinks, rope_freq;
    uint32_t heads, q_st, r_st, window;
    float scale;
    uint32_t reserved[3];
};
static_assert(sizeof(AttendDesc) % 16 == 0, "AttendDesc ABI");
static_assert(sizeof(AttendDesc) == 80, "AttendDesc size");

// ---- vj_hy4b_value_gate ------------------------------------------------------------------------------------
struct alignas(16) ValueGateDesc {
    uint64_t query, value_proj, gate, q8, s8;
    uint32_t heads, enc, q_st, gate_st;
    uint32_t q8_st, s8_st, reserved[2];
};
static_assert(sizeof(ValueGateDesc) == 80, "ValueGateDesc ABI");
constexpr uint32_t kValueEncQ8_0 = 8u; // Q8_0 disk rows (544 B per row)
constexpr uint32_t kValueEncW4 = 4u;   // VJ_Q4_DOT8 nibbles (256 B per row + f16 scale plane)

// ---- vj_hy4b_hc ----------------------------------------------------------------------------------------------
enum HcVariant : uint32_t { kHcNone = 0, kHcMla = 1, kHcFfn = 2 };
struct alignas(16) HcPost { // PostNormHcPost (MLA) / ResidualPostNormHcPost (FFN, x = mu, add = sd)
    uint64_t x, add, gamma, hc, mixes, wsc, wbias;
    uint32_t x_st, add_st, hc_st, mixes_st;
    float eps, hc_eps, aux_f; // PostNormInputs.eps, HcPost.eps, HcPost.aux0 as float
    uint32_t variant;
};
static_assert(sizeof(HcPost) == 96, "HcPost ABI");
struct alignas(16) HcPre { // HcNorm(HcFlat) + GemvF32 8 x 12288 + HcReduce + RmsF32 -> Q8 (+F32)
    uint64_t hc, mixw, mixb, mixes, red_scale, red_bias, gamma, y, q8, s8;
    uint32_t hc_st, mixes_st, y_st, q8_st;
    uint32_t s8_st, variant;
    float hc_eps, red_eps, rms_eps;
    uint32_t reserved[3];
};
static_assert(sizeof(HcPre) == 128, "HcPre ABI");
struct alignas(16) HcDesc {
    HcPost post;
    HcPre pre;
    uint64_t sync;     // 3 u32 counters (zeroed by setup / at position 0; self-resetting)
    uint64_t partials; // f32 scratch [kMaxM][9 * 192]
};
static_assert(sizeof(HcDesc) == 240, "HcDesc ABI");
constexpr uint32_t kHcMixWgsMla = 96u;  // 96 x 32 x float4 = 12288 floats of HcFlat
constexpr uint32_t kHcMixWgsFfn = 192u; // 192 x 64 = 12288
constexpr uint32_t kHcPartStride = 9u * 192u;
constexpr uint64_t kHcPartialsBytes = uint64_t(kMaxM) * kHcPartStride * 4u;
constexpr uint32_t kHcHidden = 3072u;   // the kernel's fixed d
constexpr uint32_t kHcStreams = 4u;     // the kernel's fixed hc
constexpr uint32_t kHcMixRows = 8u;
constexpr uint64_t kHcMixCols = uint64_t(kHcStreams) * kHcHidden; // 12288

// ---- vj_vm_moe_iq_16_22_batch -------------------------------------------------------------------------------
struct alignas(16) MoeBatchDesc {
    uint64_t g_sc, g_sg, g_ix, u_sc, u_sg, u_ix, d_sc, d_sg, d_ix; // expert-0 planes
    uint64_t g_ss, g_gs, g_is, u_ss, u_gs, u_is, d_ss, d_gs, d_is; // per-expert plane strides (bytes)
    uint64_t logits, bias, ids, wts;
    uint64_t x, ea, ed, lm;
    uint64_t sync;
    uint32_t rows, cols, drows, k;
    uint32_t experts, aflags, route_flags, logits_st;
    uint32_t ids_st, wts_st, x_st, ea_st;
    uint32_t ed_st, lm_st;
    float aeps, route_eps;
};
static_assert(sizeof(MoeBatchDesc) == 288 && sizeof(MoeBatchDesc) % 16 == 0, "MoeBatchDesc ABI");
constexpr uint32_t kMoeSyncBytes = 1056u; // (2 * kMaxM * 16 + kMaxM) * 4; only the first 3 u32 are live here
constexpr uint32_t kMoeK = 16u;
constexpr uint32_t kMoeRows = 512u;
constexpr uint32_t kMoeExperts = 512u;
constexpr uint32_t kMoeMaxWgs = 120u;     // 2 WGs/CU on a 60-CU MI50: every workgroup must be resident
constexpr uint32_t kMoeDefaultWgs = 120u;
constexpr uint32_t kMoeGuPairs = 256u;    // rows / 2 units per expert in the gate+up phase

// ---- what a segment replaces ---------------------------------------------------------------------------------
enum class StepKind : uint8_t { Gemv = 0, GemvW, Router, AbsorbKv, Attend, ValueGate, Hc, MoeIq, Count };
constexpr size_t kStepKinds = static_cast<size_t>(StepKind::Count);

const char* kernel_symbol(StepKind k);
uint32_t step_threads(StepKind k);

struct Step {
    StepKind kind = StepKind::Gemv;
    uint64_t desc_va = 0;
    // grid.x of the step. For Hc it is the mix workgroup count (96 / 192) and the two halves are added per chunk;
    // for AbsorbKv it is 8 * heads, for Attend heads, and for ValueGate 8 * heads. Everything else is literal.
    uint32_t grid_x = 1;
    uint8_t hc_post = 0, hc_pre = 0; // Hc: HcVariant of each half
};

// grid.x of one step for a chunk of M tokens.
uint32_t step_grid(const Step& st, uint32_t M);

struct Segment {
    uint32_t op_first = 0, op_last = 0; // [op_first, op_last) of prog_host, replaced by steps
    std::vector<Step> steps;            // dispatched in order; each waits for the previous one
};

// One rank's fast-batch state: the resolved kernel objects, the device descriptor arena, and the segments the
// recognizer matched. Empty segments() == off, and prefill_chunk then runs the hybrid batch exactly as before.
class Plan {
public:
    const std::vector<Segment>& segments() const { return segments_; }
    std::vector<Segment>& segments() { return segments_; }
    bool ready() const { return !segments_.empty(); }
    void clear();

    // The segment whose [op_first, op_last) contains `op`, or nullptr.
    const Segment* find(uint32_t op) const;

    uint64_t kernel(StepKind k) const { return ko_[static_cast<size_t>(k)]; }
    bool set_kernel(StepKind k, uint64_t ko);
    bool kernels_ready() const;

    // Device descriptor arena (descriptors + their sync counters + the HC partials), uploaded once at setup.
    uint64_t arena_va = 0, arena_bytes = 0;
    uint32_t moe_wgs = kMoeDefaultWgs;
    // Regions that must read back as zero before a launch: every HcDesc::sync (12 B) and the MoE sync block.
    std::vector<std::pair<uint64_t, uint32_t>> sync_regions;

private:
    std::vector<Segment> segments_; // sorted by op_first, non-overlapping
    uint64_t ko_[kStepKinds] = {};
};

// VJ_HY4_FAST_BATCH: "1" turns the fast batch on (it still needs the hybrid batch arena, so it also turns
// VJ_HY4_BATCH_PREFILL / VJ_HY4_BATCH_VERIFY on). VJ_HY4_FAST_BATCH_WGS sizes the MoE launch (default 120).
bool enabled();
uint32_t moe_wgs_from_env();

} // namespace vegajet::hy4f
