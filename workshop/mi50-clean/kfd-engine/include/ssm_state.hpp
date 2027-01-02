#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet {
namespace ssm {

enum class SsmFamily : uint8_t {
    Mamba2 = 0, // S_t = exp(g_t) * S_{t-1} + outer(k_t, v_t)
    GDN    = 1, // S_t = exp(g_t) * S_{t-1} + beta_t * outer(k_t, v_t - exp(g_t) * S_{t-1}^T k_t)
    KDA    = 2, // S_t = diag(alpha_t) * S_{t-1} + beta_t * outer(k_t, v_t - (diag(alpha_t) * S_{t-1})^T k_t)
};

struct SsmConfig {
    SsmFamily family         = SsmFamily::GDN;
    uint32_t  num_heads      = 1;
    uint32_t  d_k            = 64;
    uint32_t  d_v            = 64;
    uint32_t  replay_limit_L = 16; // Checkpoint flush interval (cuts S_t HBM2 writes by Lx!)
};

// Compact projected token record stored in the bounded replay buffer B (0..L-1)
struct SsmTokenInput {
    std::vector<float> q;     // [H * d_k]
    std::vector<float> k;     // [H * d_k]
    std::vector<float> v;     // [H * d_v]
    std::vector<float> decay; // [H] for Mamba2/GDN (exp(g_t)); [H * d_k] for KDA (alpha_t)
    std::vector<float> beta;  // [H] for GDN/KDA (unused/1.0 for Mamba2)
};

// ============================================================================
// Universal ReplaySSM State Manager
//   - Authoritative FP32 checkpoint S_ckpt [H, d_k, d_v]
//   - Bounded replay buffer B of <= L projected inputs
//   - Non-flush steps NEVER write S_ckpt to HBM2 (16x write reduction!)
//   - O(1) speculative prefix commit & rollback (zero S_ckpt copy!)
// ============================================================================
class ReplaySsmManager {
public:
    explicit ReplaySsmManager(const SsmConfig& cfg);

    void reset();

    // Standard single-token decode step: appends to B, computes y_t [H * d_v], flushes S_ckpt only when B.size() == L
    std::vector<float> step_decode(const SsmTokenInput& tok);

    // Speculative draft/verify batch of K tokens: appends K entries to B without touching S_ckpt, returns K outputs
    // Caller then invokes commit_speculative(accepted_count) in O(1) time!
    std::vector<std::vector<float>> verify_speculative(const std::vector<SsmTokenInput>& draft_toks);
    void commit_speculative(uint32_t accepted_count);

    // Explicitly flush replay buffer B into S_ckpt
    void flush_checkpoint();

    // Reference dense single-step update (used to validate exact equivalence)
    static void apply_single_step_dense(
        const SsmConfig& cfg,
        std::vector<float>& S,       // [H * d_k * d_v]
        const SsmTokenInput& tok,
        std::vector<float>& y_out);  // [H * d_v]

    // Model-agnostic CPU chunked WY/Neumann prefill (C=16 or C=32, ZERO SOLVE_TRI!)
    // T = (I - A)^{-1} = prod_{k=0}^{log2(C)-1} (I + A^(2^k))
    static void neumann_invert_lower_unit_tri(const float* A_strict_lower, float* T_out, uint32_t C);

    const std::vector<float>& checkpoint_state() const { return s_ckpt_; }
    size_t   replay_depth() const { return replay_buf_.size(); }
    uint64_t checkpoint_writes() const { return ckpt_writes_; }
    uint64_t total_steps_committed() const { return total_steps_; }
    const SsmConfig& config() const { return cfg_; }

private:
    SsmConfig                  cfg_;
    std::vector<float>         s_ckpt_;      // [H * d_k * d_v]
    std::vector<SsmTokenInput> replay_buf_;  // committed replay tail
    size_t                     spec_base_len_ = 0;
    bool                       in_spec_ = false;
    uint64_t                   ckpt_writes_ = 0;
    uint64_t                   total_steps_ = 0;

    // Evaluate outputs for replay_buf_[start_idx .. end_idx-1] from S_ckpt WITHOUT mutating S_ckpt
    std::vector<std::vector<float>> evaluate_replay_tail(size_t start_idx, size_t end_idx) const;
};

} // namespace ssm
} // namespace vegajet
