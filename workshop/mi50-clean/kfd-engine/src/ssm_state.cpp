#include "ssm_state.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>

namespace vegajet {
namespace ssm {

ReplaySsmManager::ReplaySsmManager(const SsmConfig& cfg)
    : cfg_(cfg),
      s_ckpt_(static_cast<size_t>(cfg.num_heads) * cfg.d_k * cfg.d_v, 0.0f) {}

void ReplaySsmManager::reset() {
    std::fill(s_ckpt_.begin(), s_ckpt_.end(), 0.0f);
    replay_buf_.clear();
    spec_base_len_ = 0;
    in_spec_       = false;
    ckpt_writes_   = 0;
    total_steps_   = 0;
}

void ReplaySsmManager::apply_single_step_dense(
    const SsmConfig& cfg,
    std::vector<float>& S,
    const SsmTokenInput& tok,
    std::vector<float>& y_out) {
    const uint32_t H = cfg.num_heads, Dk = cfg.d_k, Dv = cfg.d_v;
    y_out.assign(static_cast<size_t>(H) * Dv, 0.0f);

    for (uint32_t h = 0; h < H; ++h) {
        float*       Sh = S.data() + static_cast<size_t>(h) * Dk * Dv;
        const float* qh = tok.q.data() + static_cast<size_t>(h) * Dk;
        const float* kh = tok.k.data() + static_cast<size_t>(h) * Dk;
        const float* vh = tok.v.data() + static_cast<size_t>(h) * Dv;
        float*       yh = y_out.data() + static_cast<size_t>(h) * Dv;

        const float beta = (cfg.family == SsmFamily::Mamba2) ? 1.0f : tok.beta[h];

        // 1. Decay S <- diag(decay) * S
        if (cfg.family == SsmFamily::KDA) {
            const float* ah = tok.decay.data() + static_cast<size_t>(h) * Dk;
            for (uint32_t i = 0; i < Dk; ++i) {
                const float a = ah[i];
                float* row = Sh + static_cast<size_t>(i) * Dv;
                for (uint32_t j = 0; j < Dv; ++j) row[j] *= a;
            }
        } else {
            const float g = tok.decay[h];
            for (size_t idx = 0; idx < static_cast<size_t>(Dk) * Dv; ++idx) Sh[idx] *= g;
        }

        // 2. Delta rule (GDN & KDA): delta_v = beta * (v - S^T k); Mamba2: delta_v = v
        std::vector<float> dv(Dv, 0.0f);
        if (cfg.family == SsmFamily::Mamba2) {
            for (uint32_t j = 0; j < Dv; ++j) dv[j] = vh[j];
        } else {
            for (uint32_t j = 0; j < Dv; ++j) {
                float pred = 0.0f;
                for (uint32_t i = 0; i < Dk; ++i) pred += Sh[static_cast<size_t>(i) * Dv + j] * kh[i];
                dv[j] = beta * (vh[j] - pred);
            }
        }

        // 3. Rank-1 update S += outer(k, dv) and output y = S^T q
        for (uint32_t i = 0; i < Dk; ++i) {
            const float ki = kh[i];
            const float qi = qh[i];
            float* row = Sh + static_cast<size_t>(i) * Dv;
            for (uint32_t j = 0; j < Dv; ++j) {
                const float s_new = row[j] + ki * dv[j];
                row[j] = s_new;
                yh[j] += qi * s_new;
            }
        }
    }
}

std::vector<std::vector<float>> ReplaySsmManager::evaluate_replay_tail(size_t start_idx, size_t end_idx) const {
    // Low-rank replay: computes exact y_t from read-only S_ckpt + replay_buf_[0..end_idx-1]
    // WITHOUT writing S_ckpt back to HBM2!
    // For each token t in 0..end_idx-1:
    //   S_t = D_t S_ckpt + sum_{u=0}^{t} outer(tilde_k_{t,u}, dv_u)
    //   where S_ckpt is ONLY read (for S_ckpt^T k_t and S_ckpt^T q_t)!
    const uint32_t H = cfg_.num_heads, Dk = cfg_.d_k, Dv = cfg_.d_v;
    const size_t T = end_idx;
    std::vector<std::vector<float>> outputs;
    outputs.reserve(end_idx - start_idx);
    for (size_t t = start_idx; t < end_idx; ++t) {
        outputs.emplace_back(static_cast<size_t>(H) * Dv, 0.0f);
    }

    // Track cumulative decay factors per head & key dim from checkpoint
    // cum_decay[h][t][i] = product_{r=0..t} decay_r[h][i]
    for (uint32_t h = 0; h < H; ++h) {
        const float* Sh = s_ckpt_.data() + static_cast<size_t>(h) * Dk * Dv;

        // Effective scaled keys in replay history: hist_k[u][i], hist_dv[u][j]
        // At step t, decay all existing hist_k[u] by step-t decay before delta prediction & rank-1 append!
        std::vector<std::vector<float>> hist_k(T, std::vector<float>(Dk, 0.0f));
        std::vector<std::vector<float>> hist_dv(T, std::vector<float>(Dv, 0.0f));
        std::vector<float> cum_d(Dk, 1.0f);

        for (size_t t = 0; t < T; ++t) {
            const auto& tok = replay_buf_[t];
            const float* qh = tok.q.data() + static_cast<size_t>(h) * Dk;
            const float* kh = tok.k.data() + static_cast<size_t>(h) * Dk;
            const float* vh = tok.v.data() + static_cast<size_t>(h) * Dv;
            const float beta = (cfg_.family == SsmFamily::Mamba2) ? 1.0f : tok.beta[h];

            // Advance cumulative decay and decay all historical low-rank keys
            for (uint32_t i = 0; i < Dk; ++i) {
                const float d_step = (cfg_.family == SsmFamily::KDA)
                                     ? tok.decay[static_cast<size_t>(h) * Dk + i]
                                     : tok.decay[h];
                cum_d[i] *= d_step;
                for (size_t u = 0; u < t; ++u) hist_k[u][i] *= d_step;
            }

            // Compute dv_t using read-only S_ckpt + low-rank replay history
            std::vector<float>& dv = hist_dv[t];
            if (cfg_.family == SsmFamily::Mamba2) {
                for (uint32_t j = 0; j < Dv; ++j) dv[j] = vh[j];
            } else {
                // pred = (diag(cum_d) * S_ckpt)^T k_t + sum_{u<t} (hist_k[u] . k_t) * hist_dv[u]
                std::vector<float> pred(Dv, 0.0f);
                for (uint32_t i = 0; i < Dk; ++i) {
                    const float w = cum_d[i] * kh[i];
                    const float* row = Sh + static_cast<size_t>(i) * Dv;
                    for (uint32_t j = 0; j < Dv; ++j) pred[j] += w * row[j];
                }
                for (size_t u = 0; u < t; ++u) {
                    float dot = 0.0f;
                    for (uint32_t i = 0; i < Dk; ++i) dot += hist_k[u][i] * kh[i];
                    for (uint32_t j = 0; j < Dv; ++j) pred[j] += dot * hist_dv[u][j];
                }
                for (uint32_t j = 0; j < Dv; ++j) dv[j] = beta * (vh[j] - pred[j]);
            }

            // Append rank-1 term for step t
            std::memcpy(hist_k[t].data(), kh, Dk * sizeof(float));

            // Emit y_t if t >= start_idx: y_t = (diag(cum_d) * S_ckpt)^T q_t + sum_{u<=t} (hist_k[u] . q_t) * hist_dv[u]
            if (t >= start_idx) {
                float* yh = outputs[t - start_idx].data() + static_cast<size_t>(h) * Dv;
                for (uint32_t i = 0; i < Dk; ++i) {
                    const float w = cum_d[i] * qh[i];
                    const float* row = Sh + static_cast<size_t>(i) * Dv;
                    for (uint32_t j = 0; j < Dv; ++j) yh[j] += w * row[j];
                }
                for (size_t u = 0; u <= t; ++u) {
                    float dot = 0.0f;
                    for (uint32_t i = 0; i < Dk; ++i) dot += hist_k[u][i] * qh[i];
                    for (uint32_t j = 0; j < Dv; ++j) yh[j] += dot * hist_dv[u][j];
                }
            }
        }
    }
    return outputs;
}

std::vector<float> ReplaySsmManager::step_decode(const SsmTokenInput& tok) {
    assert(!in_spec_);
    const size_t idx = replay_buf_.size();
    replay_buf_.push_back(tok);
    auto outs = evaluate_replay_tail(idx, idx + 1u);
    ++total_steps_;
    if (replay_buf_.size() >= cfg_.replay_limit_L) {
        flush_checkpoint();
    }
    return outs[0];
}

std::vector<std::vector<float>> ReplaySsmManager::verify_speculative(const std::vector<SsmTokenInput>& draft_toks) {
    assert(!in_spec_);
    spec_base_len_ = replay_buf_.size();
    in_spec_       = true;
    for (const auto& t : draft_toks) replay_buf_.push_back(t);
    return evaluate_replay_tail(spec_base_len_, replay_buf_.size());
}

void ReplaySsmManager::commit_speculative(uint32_t accepted_count) {
    assert(in_spec_);
    assert(spec_base_len_ + accepted_count <= replay_buf_.size());
    // O(1) prefix commit & rollback! ZERO S_ckpt mutation or memcpy!
    replay_buf_.resize(spec_base_len_ + accepted_count);
    in_spec_ = false;
    total_steps_ += accepted_count;
    if (replay_buf_.size() >= cfg_.replay_limit_L) {
        flush_checkpoint();
    }
}

void ReplaySsmManager::flush_checkpoint() {
    if (replay_buf_.empty()) return;
    std::vector<float> dummy_y;
    for (const auto& tok : replay_buf_) {
        apply_single_step_dense(cfg_, s_ckpt_, tok, dummy_y);
    }
    replay_buf_.clear();
    ++ckpt_writes_;
}

// Exact Neumann Series Inverse for strictly lower-triangular A (dim C = power of 2, e.g. 16 or 32):
//   T = (I - A)^{-1} = prod_{k=0}^{log2(C)-1} (I + A^{2^k})   (ZERO SOLVE_TRI!)
void ReplaySsmManager::neumann_invert_lower_unit_tri(const float* A_strict_lower, float* T_out, uint32_t C) {
    std::vector<float> P(static_cast<size_t>(C) * C, 0.0f);
    std::vector<float> T(static_cast<size_t>(C) * C, 0.0f);
    std::vector<float> tmp(static_cast<size_t>(C) * C, 0.0f);

    // P = A (strictly lower triangular), T = I + A
    for (uint32_t i = 0; i < C; ++i) {
        T[i * C + i] = 1.0f;
        for (uint32_t j = 0; j < i; ++j) {
            float v = A_strict_lower[i * C + j];
            P[i * C + j] = v;
            T[i * C + j] = v;
        }
    }

    // log2(C) - 1 squaring iterations: P <- P^2; T <- T * (I + P) = T + T * P
    for (uint32_t step = 2u; step < C; step <<= 1u) {
        // P_next = P * P (strictly lower triangular with band >= step)
        std::fill(tmp.begin(), tmp.end(), 0.0f);
        for (uint32_t i = step; i < C; ++i) {
            for (uint32_t j = 0; j + step <= i; ++j) {
                float s = 0.0f;
                for (uint32_t k = j + 1u; k < i; ++k) s += P[i * C + k] * P[k * C + j];
                tmp[i * C + j] = s;
            }
        }
        P.swap(tmp);

        // T <- T + T * P
        std::fill(tmp.begin(), tmp.end(), 0.0f);
        for (uint32_t i = 0; i < C; ++i) {
            for (uint32_t j = 0; j <= i; ++j) {
                float s = T[i * C + j];
                for (uint32_t k = j + step; k <= i; ++k) s += T[i * C + k] * P[k * C + j];
                tmp[i * C + j] = s;
            }
        }
        T.swap(tmp);
    }
    std::memcpy(T_out, T.data(), static_cast<size_t>(C) * C * sizeof(float));
}

} // namespace ssm
} // namespace vegajet
