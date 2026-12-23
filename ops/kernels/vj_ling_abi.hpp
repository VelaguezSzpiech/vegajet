// SPDX-License-Identifier: AGPL-3.0-only
// Kernarg ABI of the bailingmoe3 (Ling-3.2-Air) KDA and grouped-router kernels.
// Each kernel takes exactly ONE by-value struct at kernarg offset 0. sizeof() is a multiple of 8, so the
// implicit block (hidden_block_count_x) starts exactly at sizeof(struct) == the launcher's kernarg_bytes.
// The same header is used by hipcc (device), by the CPU emulator and mirrored by the Python ctypes tests.
#pragma once
#include <cstddef>
#include <cstdint>

namespace vjling {

// VEGAJET_MOE_W4_DOT8=1: marker in a routed-expert argument's gate_row0 / up_row0 / pad0 field. The low
// 31 bits carry the total expert count of the tensor; the high bit selects the native VJ_Q4_DOT8 row decoder
// (nibble plane then FP16 scale plane) instead of the in-place GGUF K-quant block decoder. Default 0 keeps
// every existing layout bit-for-bit unchanged.
constexpr uint32_t kMoeW4Marker = 0x80000000u;

// ---------------------------------------------------------------------------------------------
// KDA (bailingmoe3 recurrent layer), head_dim 128, one work-group (1024 threads) per head.
// Shapes for Ling-3.2-Air: n_head 32, d_inner 4096, d_conv 4.
// All tensors use the llama.cpp / ggml memory layout of the same object, so GGUF weights and
// llama.cpp recurrent-state dumps can be bound without repacking:
//   conv_w{q,k,v}  ggml {d_conv=4, 1, d_inner}: w[ch*4 + tap]
//   conv state     ggml r-state row: [qkv(3)][ch(4096)][tap(3)], tap 0 = oldest
//   ssm state      ggml s-state row: [head(32)][v j(128)][k i(128)]  (k contiguous; S[i][j] logical)
//   ssm_a          exp(A_log) as written by conversion/bailingmoe3.py, [n_head]
// Projections (outputs of the wq/wk/wv/ssm_f_a/ssm_g_a/ssm_beta GEMVs, fp32, pre-conv / pre-bias) are
// read from one row per token: proj[t*proj_stride + off_*].
// Snapshots follow ggml_gated_delta_net(K = n_snap): slot s (0 <= s < min(T, n_snap)) receives the
// state after token T-1-s (slot 0 = final state). The conv ring is written the same way
// (bailingmoe3_causal_conv1d's per-slot conv_snap). state_out slot 0 may alias state_in and conv_out
// slot 0 may alias conv_in: every element is read and written by the same work-item of the one
// work-group that owns the head.
// ---------------------------------------------------------------------------------------------
struct KdaArgs {
    const float* proj;        //  0
    const float* conv_wq;     //  8
    const float* conv_wk;     // 16
    const float* conv_wv;     // 24
    const float* conv_in;     // 32
    float*       conv_out;    // 40
    const float* dt_bias;     // 48  [d_inner]
    const float* ssm_a;       // 56  [n_head]
    const float* norm_w;      // 64  ssm_norm.weight [128]
    const float* state_in;    // 72
    float*       state_out;   // 80
    float*       out;         // 88  [T][out_stride], gated + RMS-normed head outputs (input of wo)
    uint32_t T;               // 96  tokens in this chunk (1 = decode)
    uint32_t proj_stride;     // 100 floats per token row of proj
    uint32_t off_q;           // 104
    uint32_t off_k;           // 108
    uint32_t off_v;           // 112
    uint32_t off_f;           // 116 ssm_f_a output (gate pre-activation, bias not yet added)
    uint32_t off_g;           // 120 ssm_g_a output (output gate pre-sigmoid)
    uint32_t off_beta;        // 124 ssm_beta output [n_head] (pre-sigmoid)
    uint32_t out_stride;      // 128 floats per token row of out
    uint32_t n_snap;          // 132 >= 1
    uint32_t conv_slot_stride;   // 136 floats between conv_out slots
    uint32_t state_slot_stride;  // 140 floats between state_out slots
    float    gate_lower_bound;   // 144 kda.gate_lower_bound (-5)
    float    eps;                // 148 attention.layer_norm_rms_epsilon (1e-6)
};
static_assert(sizeof(KdaArgs) == 152, "KdaArgs ABI");
static_assert(sizeof(KdaArgs) % 8 == 0, "hidden block must start at sizeof(KdaArgs)");
static_assert(offsetof(KdaArgs, T) == 96 && offsetof(KdaArgs, eps) == 148, "KdaArgs ABI");

constexpr uint32_t kKdaHeadDim = 128;
constexpr uint32_t kKdaThreads = 1024;
constexpr uint32_t kKdaDConv   = 4;

// ---------------------------------------------------------------------------------------------
// Grouped sigmoid router (DeepSeek-V3 group-limited top-k as in llama.cpp build_moe_ffn), one
// work-group (512 threads = 8 waves = 8 groups) per token. Ling-3.2-Air: 512 experts, 8 groups of 64,
// 4 groups used, top-8, sigmoid gating, exp_probs_b selection bias, norm_w, scale 2.5.
// ---------------------------------------------------------------------------------------------
struct RouterArgs {
    const float* logits;      //  0  [M][logit_stride] ffn_gate_inp output (fp32)
    const float* bias;        //  8  exp_probs_b.bias [512] (may be null)
    int32_t*     ids;         // 16  [M][8]
    float*       weights;     // 24  [M][8]
    uint32_t logit_stride;    // 32
    uint32_t norm_w;          // 36  expert_weights_norm (1)
    float    w_scale;         // 40  expert_weights_scale (2.5); 0 or 1 = no scaling (llama.cpp rule)
    uint32_t pad0;            // 44
};
static_assert(sizeof(RouterArgs) == 48, "RouterArgs ABI");
static_assert(sizeof(RouterArgs) % 8 == 0, "hidden block must start at sizeof(RouterArgs)");

constexpr uint32_t kRouterExperts   = 512;
constexpr uint32_t kRouterGroups    = 8;
constexpr uint32_t kRouterPerGroup  = 64;
constexpr uint32_t kRouterGroupUsed = 4;
constexpr uint32_t kRouterTopK      = 8;
constexpr uint32_t kRouterThreads   = 512;

// ---------------------------------------------------------------------------------------------
// ---- K-quant routed-expert MoE (vj_ling_kq_moe.hip) ABI ---------------------------------------------------------------------------------------
struct alignas(8) VjLingKqGuArgs {   // 104 B
    const void*    gate;               //   0  raw GGUF blocks [expert][gate_row0+row][gate_row_bytes]
    const void*    up;                 //   8  raw GGUF blocks [expert][up_row0+row][up_row_bytes]
    const int32_t* ids;                //  16  [nslots] routed expert ids
    const int8_t*  xq;                 //  24  activation int8, k values
    const float*   xd;                 //  32  k/32 activation scales
    float*         mid;                //  40  [nslots][mid_stride] fp32 swiglu output
    uint32_t       k;                  //  48  cols = 2560
    uint32_t       rows;               //  52  d_ff rows owned by this rank = 256
    uint32_t       gate_row_bytes;     //  56  k/256*144 (Q4_K), *176 (Q5_K), *210 (Q6_K)
    uint32_t       up_row_bytes;       //  60
    uint64_t       gate_expert_stride; //  64  full_rows * gate_row_bytes (768 * row_bytes)
    uint64_t       up_expert_stride;   //  72
    float          clamp;              //  80  swiglu clamp, <= 0 disables
    uint32_t       nslots;             //  84
    uint32_t       gate_row0;          //  88  first owned row inside the full d_ff stack
    uint32_t       up_row0;            //  92
    uint32_t       mid_stride;         //  96  elements per slot in `mid`
    uint32_t       pad0;               // 100
};

// Fused gate + up + SwiGLU + int8 requant (vj_ling_kq_gu_q8_*, VJ_LING_KQ_FUSED default on): VjLingKqGuArgs with the
// fp32 `mid` replaced by the int8 codes / fp32 per-32-row scales vj_ling_kq_down_* reads. Grid (rows / 32 x 256,
// top_k), wg 256: one work-group = one 32-row scale group. rows must be a multiple of 32.
struct alignas(8) VjLingKqGuQ8Args {  // 112 B
    const void*    gate;               //   0
    const void*    up;                 //   8
    const int32_t* ids;                //  16
    const int8_t*  xq;                 //  24
    const float*   xd;                 //  32
    int8_t*        out_q8;             //  40  [nslots][q8_stride] int8 SwiGLU codes (eq)
    float*         out_d;              //  48  [nslots][d_stride] fp32 (fp16-rounded) scale per 32 rows (es)
    uint32_t       k;                  //  56  cols = 2560
    uint32_t       rows;               //  60  d_ff rows owned by this rank = 256 (multiple of 32)
    uint32_t       gate_row_bytes;     //  64
    uint32_t       up_row_bytes;       //  68
    uint64_t       gate_expert_stride; //  72
    uint64_t       up_expert_stride;   //  80
    float          clamp;              //  88  swiglu clamp, <= 0 disables
    uint32_t       nslots;             //  92
    uint32_t       gate_row0;          //  96
    uint32_t       up_row0;            // 100
    uint32_t       q8_stride;          // 104  bytes per slot in out_q8 (rows)
    uint32_t       d_stride;           // 108  floats per slot in out_d (rows / 32)
};

struct alignas(8) VjLingKqDownArgs { // 80 B
    const void*    w;                  //   0  raw GGUF blocks [expert][d_model][row_bytes_full]
    const int32_t* ids;                //   8
    const int8_t*  mid_q8;             //  16  [nslots][k] int8
    const float*   mid_d;              //  24  [nslots][k/32]
    float*         out;                //  32  [nslots][d_model] partial sums over this rank's K slice
    uint32_t       d_model;            //  40  2560
    uint32_t       k;                  //  44  K elements of this rank's slice, a multiple of 256 (256 at TP=3)
    uint32_t       row_bytes_full;     //  48  d_ff_total/256*block_bytes (432 for Q4_K)
    uint32_t       k_off_bytes;        //  52  byte offset of this rank's K slice in a full row (0: the image holds only the slice)
    uint64_t       expert_stride;      //  56  d_model * row_bytes_full
    uint32_t       nslots;             //  64
    uint32_t       mid_stride;         //  68  k
    uint32_t       mid_d_stride;       //  72  k/32
    uint32_t       pad0;               //  76
};

struct alignas(8) VjLingKqRequantArgs { // 40 B
    const float* mid;                  //   0  [nslots][stride]
    int8_t*      out_q8;               //   8
    float*       out_d;                //  16
    uint32_t     group;                //  24  rows per scale group = 32
    uint32_t     nslots;               //  28
    uint32_t     rows;                 //  32
    uint32_t     stride;               //  36
};

static_assert(sizeof(VjLingKqGuArgs) == 104u, "kernarg bytes must be exact");
static_assert(sizeof(VjLingKqGuQ8Args) == 112u, "kernarg bytes must be exact");
static_assert(offsetof(VjLingKqGuQ8Args, gate_expert_stride) == 72u && offsetof(VjLingKqGuQ8Args, d_stride) == 108u,
              "ABI drift");
static_assert(sizeof(VjLingKqDownArgs) == 80u, "kernarg bytes must be exact");
static_assert(sizeof(VjLingKqRequantArgs) == 40u, "kernarg bytes must be exact");
static_assert(offsetof(VjLingKqGuArgs, gate_expert_stride) == 64u, "ABI drift");
static_assert(offsetof(VjLingKqDownArgs, expert_stride) == 56u, "ABI drift");


}  // namespace vjling
