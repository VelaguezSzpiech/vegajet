#include "kv_controller.hpp"
#include "quant_repacker.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vegajet {
namespace kv {

using vegajet::quant::f32_to_fp16;
using vegajet::quant::fp16_to_f32;

uint32_t kv_vec_bytes(KvPageFormat fmt, uint32_t head_dim) {
    switch (fmt) {
        case KvPageFormat::Q8_0:
            // [D/32] FP16 scales (2 B each) + [D] int8_t
            return (head_dim / 32u) * 2u + head_dim;
        case KvPageFormat::Q4_0:
            // [D/32] FP16 scales (2 B each) + [D/2] packed int4 pairs
            return (head_dim / 32u) * 2u + (head_dim / 2u);
        case KvPageFormat::TQ3_3P5:
            // Per 64-elem group: 2 B d_lm + 2 B d_qjl + 24 B (64x3b) + 4 B (32x1b QJL) = 32 B
            return (head_dim / 64u) * 32u;
    }
    return head_dim * 2u;
}

uint32_t kv_page_bytes_single_head(KvPageFormat fmt, uint32_t page_tokens, uint32_t head_dim) {
    return page_tokens * kv_vec_bytes(fmt, head_dim);
}

uint64_t KvModelSpec::bytes_per_token_per_gpu(KvPageFormat fmt) const {
    const uint32_t tp = std::max<uint32_t>(1u, tp_world_size);
    if (is_mla) {
        // MLA stores a single compressed latent vector per layer (often sequence-sharded across TP)
        const uint64_t vec_b = kv_vec_bytes(fmt, mla_latent_dim);
        return (static_cast<uint64_t>(num_attn_layers) * vec_b + tp - 1u) / tp;
    }
    // GQA/MHA: K + V per KV head; when num_kv_heads >= tp, heads are split across TP; else replicated
    const uint32_t local_kv = (num_kv_heads >= tp) ? ((num_kv_heads + tp - 1u) / tp) : num_kv_heads;
    const uint64_t vec_b = kv_vec_bytes(fmt, head_dim);
    return static_cast<uint64_t>(num_attn_layers) * 2ULL * local_kv * vec_b;
}

void fwht64_cpu(const float* in, float* out) {
    float tmp[64];
    std::memcpy(tmp, in, sizeof(tmp));
    for (uint32_t s = 1u; s < 64u; s <<= 1u) {
        for (uint32_t i = 0; i < 64u; i += (s << 1u)) {
            for (uint32_t j = 0; j < s; ++j) {
                float a = tmp[i + j];
                float b = tmp[i + j + s];
                tmp[i + j]     = a + b;
                tmp[i + j + s] = a - b;
            }
        }
    }
    for (uint32_t i = 0; i < 64u; ++i) out[i] = tmp[i] * 0.125f;
}

void kv_encode_q8(const float* x, uint32_t D, uint8_t* dst) {
    const uint32_t nb = D / 32u;
    auto* scales = reinterpret_cast<uint16_t*>(dst);
    auto* qs     = reinterpret_cast<int8_t*>(dst + nb * 2u);
    for (uint32_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(x[b * 32u + i]));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        scales[b] = f32_to_fp16(d);
        for (uint32_t i = 0; i < 32u; ++i) {
            int q = static_cast<int>(std::lrintf(x[b * 32u + i] * inv_d));
            qs[b * 32u + i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
    }
}

void kv_decode_q8(const uint8_t* src, uint32_t D, float* dst) {
    const uint32_t nb = D / 32u;
    const auto* scales = reinterpret_cast<const uint16_t*>(src);
    const auto* qs     = reinterpret_cast<const int8_t*>(src + nb * 2u);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_f32(scales[b]);
        for (uint32_t i = 0; i < 32u; ++i) dst[b * 32u + i] = d * static_cast<float>(qs[b * 32u + i]);
    }
}

void kv_encode_q4(const float* x, uint32_t D, uint8_t* dst) {
    const uint32_t nb = D / 32u;
    auto* scales = reinterpret_cast<uint16_t*>(dst);
    uint8_t* qs  = dst + nb * 2u;
    for (uint32_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(x[b * 32u + i]));
        const float d = amax / 7.0f;
        const float inv_d = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
        scales[b] = f32_to_fp16(d);
        for (uint32_t i = 0; i < 16u; ++i) {
            int q0 = std::max(-7, std::min(7, static_cast<int>(std::lrintf(x[b * 32u + 2u * i]     * inv_d))));
            int q1 = std::max(-7, std::min(7, static_cast<int>(std::lrintf(x[b * 32u + 2u * i + 1] * inv_d))));
            qs[b * 16u + i] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
        }
    }
}

void kv_decode_q4(const uint8_t* src, uint32_t D, float* dst) {
    const uint32_t nb = D / 32u;
    const auto* scales = reinterpret_cast<const uint16_t*>(src);
    const uint8_t* qs  = src + nb * 2u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_f32(scales[b]);
        for (uint32_t i = 0; i < 16u; ++i) {
            uint8_t p = qs[b * 16u + i];
            int8_t q0 = static_cast<int8_t>((p & 0xFu) << 4) >> 4;
            int8_t q1 = static_cast<int8_t>(p & 0xF0u) >> 4;
            dst[b * 32u + 2u * i]     = d * static_cast<float>(q0);
            dst[b * 32u + 2u * i + 1] = d * static_cast<float>(q1);
        }
    }
}

// 3.5-bit TQ3: FWHT-64 + 3-bit Gaussian Lloyd-Max + 0.5-bit paired QJL residual sign correction
// Layout per 64-element block (32 bytes):
//   uint16_t d_lm;        // RMS std of FWHT-64 rotated coordinates
//   uint16_t d_qjl;       // Residual magnitude scale for pair QJL correction
//   uint32_t lm3[6];      // 192 bits = 64 x 3-bit centroid indices (bit offset i*3)
//   uint32_t qjl_signs;   // 32 bits = 1-bit sign of (r[2j] + r[2j+1]) per pair j in [0..31]
void kv_encode_tq3(const float* x, uint32_t D, uint8_t* dst) {
    const uint32_t ng = D / 64u;
    for (uint32_t g = 0; g < ng; ++g) {
        float h[64];
        fwht64_cpu(x + g * 64u, h);
        double sq = 0.0;
        for (uint32_t i = 0; i < 64u; ++i) sq += static_cast<double>(h[i]) * h[i];
        const float sigma = static_cast<float>(std::sqrt(sq / 64.0));
        const float inv_sigma = (sigma > 1e-8f) ? (1.0f / sigma) : 0.0f;

        uint32_t lm3[6] = {0, 0, 0, 0, 0, 0};
        float res[64];
        for (uint32_t i = 0; i < 64u; ++i) {
            float z = h[i] * inv_sigma;
            uint32_t best = 0;
            float best_d = std::fabs(z - kLloydMax3Centroids[0]);
            for (uint32_t c = 1u; c < 8u; ++c) {
                float d = std::fabs(z - kLloydMax3Centroids[c]);
                if (d < best_d) { best_d = d; best = c; }
            }
            const uint32_t bit = i * 3u;
            const uint32_t w   = bit >> 5;
            const uint32_t sh  = bit & 31u;
            lm3[w] |= (best << sh);
            if (sh > 29u) lm3[w + 1u] |= (best >> (32u - sh));
            res[i] = h[i] - sigma * kLloydMax3Centroids[best];
        }

        // 0.5-bit QJL paired residual sign correction (preserves unbiased inner product in FWHT domain)
        uint32_t qjl_signs = 0u;
        float r_abs_sum = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) {
            float pair_r = 0.5f * (res[2u * j] + res[2u * j + 1u]);
            if (pair_r >= 0.0f) qjl_signs |= (1u << j);
            r_abs_sum += std::fabs(pair_r);
        }
        const float d_qjl = r_abs_sum / 32.0f;

        uint8_t* out = dst + g * 32u;
        uint16_t hdr[2] = {f32_to_fp16(sigma), f32_to_fp16(d_qjl)};
        std::memcpy(out, hdr, 4u);
        std::memcpy(out + 4u, lm3, 24u);
        std::memcpy(out + 28u, &qjl_signs, 4u);
    }
}

void kv_decode_tq3(const uint8_t* src, uint32_t D, float* dst) {
    const uint32_t ng = D / 64u;
    for (uint32_t g = 0; g < ng; ++g) {
        const uint8_t* in = src + g * 32u;
        uint16_t hdr[2];
        uint32_t lm3[6];
        uint32_t qjl_signs = 0u;
        std::memcpy(hdr, in, 4u);
        std::memcpy(lm3, in + 4u, 24u);
        std::memcpy(&qjl_signs, in + 28u, 4u);
        const float sigma = fp16_to_f32(hdr[0]);
        const float d_qjl = fp16_to_f32(hdr[1]);

        float h[64];
        for (uint32_t i = 0; i < 64u; ++i) {
            const uint32_t bit = i * 3u;
            const uint32_t w   = bit >> 5;
            const uint32_t sh  = bit & 31u;
            uint32_t code = (lm3[w] >> sh) & 7u;
            if (sh > 29u) code |= ((lm3[w + 1u] << (32u - sh)) & 7u);
            const float sgn = ((qjl_signs >> (i >> 1)) & 1u) ? 1.0f : -1.0f;
            h[i] = sigma * kLloydMax3Centroids[code] + d_qjl * sgn;
        }
        // FWHT-64 is self-inverse (orthogonal symmetric)!
        fwht64_cpu(h, dst + g * 64u);
    }
}

void kv_demote_vec_q8_to_q4(const uint8_t* src_q8, uint32_t D, uint8_t* dst_q4) {
    std::vector<float> tmp(D);
    kv_decode_q8(src_q8, D, tmp.data());
    kv_encode_q4(tmp.data(), D, dst_q4);
}

void kv_demote_vec_q4_to_tq3(const uint8_t* src_q4, uint32_t D, uint8_t* dst_tq3) {
    std::vector<float> tmp(D);
    kv_decode_q4(src_q4, D, tmp.data());
    kv_encode_tq3(tmp.data(), D, dst_tq3);
}

// ============================================================================
// MinimaKvController Implementation
// ============================================================================
MinimaKvController::MinimaKvController(const KvModelSpec& spec, const KvTierConfig& cfg)
    : spec_(spec), cfg_(cfg) {
    const uint64_t q8_full = static_cast<uint64_t>(cfg_.planned_max_context) *
                             spec_.bytes_per_token_per_gpu(KvPageFormat::Q8_0);
    const uint64_t safe_cap = static_cast<uint64_t>(static_cast<double>(cfg_.kv_vram_budget_bytes) * cfg_.watermark_ratio);
    // AUTO-BYPASS when 100% Q8_0 fits comfortably at target context (e.g. hybrid GDN+Attn Qwen3.8!)
    auto_bypass_ = (q8_full <= safe_cap);
}

uint64_t MinimaKvController::page_total_bytes(KvPageFormat fmt, uint32_t tokens) const {
    return static_cast<uint64_t>(tokens) * spec_.bytes_per_token_per_gpu(fmt);
}

uint32_t MinimaKvController::append_page(uint32_t num_tokens, uint64_t step) {
    KvPageMeta m;
    m.logical_page_id = static_cast<uint32_t>(pages_.size());
    m.num_tokens      = num_tokens;
    m.format          = KvPageFormat::Q8_0;
    m.bytes_used      = page_total_bytes(KvPageFormat::Q8_0, num_tokens);
    m.attn_mass_ema   = 0.0f;
    m.last_step       = step;
    m.pinned_sink     = (m.logical_page_id == 0u); // Attention sink page 0 always stays Q8_0
    pages_.push_back(m);
    total_tokens_ += num_tokens;
    bytes_used_   += m.bytes_used;
    return m.logical_page_id;
}

void MinimaKvController::record_page_attention(uint32_t page_id, float attn_mass, uint64_t step) {
    if (page_id >= pages_.size()) return;
    auto& p = pages_[page_id];
    p.attn_mass_ema = (p.attn_mass_ema == 0.0f) ? attn_mass : (0.85f * p.attn_mass_ema + 0.15f * attn_mass);
    p.last_step = step;
}

std::vector<MinimaKvController::DemotionOp> MinimaKvController::enforce_budget(uint64_t /*current_step*/) {
    std::vector<DemotionOp> ops;
    if (auto_bypass_) return ops; // ZERO overhead on hybrid models where Q8_0 fits!

    const uint64_t hi_water = static_cast<uint64_t>(static_cast<double>(cfg_.kv_vram_budget_bytes) * cfg_.watermark_ratio);
    if (bytes_used_ <= hi_water) return ops;

    // Identify pinned pages:
    //  1. Sink page 0
    //  2. Recent window (last recent_window_tokens)
    //  3. Top anchor_fraction (e.g. 10%) highest attn_mass_ema pages
    const uint32_t n = static_cast<uint32_t>(pages_.size());
    std::vector<bool> pinned(n, false);
    if (n > 0) pinned[0] = true;

    uint64_t rec_tok = 0;
    for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
        pinned[i] = true;
        rec_tok += pages_[i].num_tokens;
        if (rec_tok >= cfg_.recent_window_tokens) break;
    }

    // Rank non-recent pages by attn_mass_ema descending and pin top anchor_fraction as Anchor pages
    std::vector<uint32_t> cand;
    cand.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (!pinned[i]) cand.push_back(i);
    }
    const uint32_t n_anchors = static_cast<uint32_t>(std::ceil(static_cast<double>(n) * cfg_.anchor_fraction));
    std::sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) {
        return pages_[a].attn_mass_ema > pages_[b].attn_mass_ema;
    });
    for (uint32_t k = 0; k < std::min<uint32_t>(n_anchors, static_cast<uint32_t>(cand.size())); ++k) {
        pinned[cand[k]] = true;
    }

    // Collect stale candidates sorted coldest-first (lowest attn_mass_ema, then oldest)
    std::vector<uint32_t> stale;
    for (uint32_t i = 0; i < n; ++i) {
        if (!pinned[i]) stale.push_back(i);
    }
    std::sort(stale.begin(), stale.end(), [&](uint32_t a, uint32_t b) {
        if (std::fabs(pages_[a].attn_mass_ema - pages_[b].attn_mass_ema) > 1e-7f)
            return pages_[a].attn_mass_ema < pages_[b].attn_mass_ema;
        return pages_[a].last_step < pages_[b].last_step;
    });

    // Pass 1: Lazily demote stale Q8_0 -> Q4_0 FIRST
    for (uint32_t pid : stale) {
        if (bytes_used_ <= hi_water) break;
        if (pages_[pid].format != KvPageFormat::Q8_0) continue;
        const uint64_t old_b = pages_[pid].bytes_used;
        const uint64_t new_b = page_total_bytes(KvPageFormat::Q4_0, pages_[pid].num_tokens);
        pages_[pid].format     = KvPageFormat::Q4_0;
        pages_[pid].bytes_used = new_b;
        bytes_used_ -= (old_b - new_b);
        ++demotions_q4_;
        ops.push_back(DemotionOp{pid, KvPageFormat::Q8_0, KvPageFormat::Q4_0});
    }

    // Pass 2: Only if Q4_0 STILL exceeds watermark, demote coldest Q4_0 -> TQ3_3P5 (3.5-bit)
    for (uint32_t pid : stale) {
        if (bytes_used_ <= hi_water) break;
        if (pages_[pid].format != KvPageFormat::Q4_0) continue;
        const uint64_t old_b = pages_[pid].bytes_used;
        const uint64_t new_b = page_total_bytes(KvPageFormat::TQ3_3P5, pages_[pid].num_tokens);
        pages_[pid].format     = KvPageFormat::TQ3_3P5;
        pages_[pid].bytes_used = new_b;
        bytes_used_ -= (old_b - new_b);
        ++demotions_tq3_;
        ops.push_back(DemotionOp{pid, KvPageFormat::Q4_0, KvPageFormat::TQ3_3P5});
    }
    return ops;
}

KvControllerStats MinimaKvController::stats() const {
    KvControllerStats st;
    st.auto_bypass      = auto_bypass_;
    st.total_pages      = static_cast<uint32_t>(pages_.size());
    st.bytes_used       = bytes_used_;
    st.bytes_if_all_q8  = total_tokens_ * spec_.bytes_per_token_per_gpu(KvPageFormat::Q8_0);
    st.demotions_to_q4  = demotions_q4_;
    st.demotions_to_tq3 = demotions_tq3_;
    for (const auto& p : pages_) {
        if (p.format == KvPageFormat::Q8_0) ++st.pages_q8;
        else if (p.format == KvPageFormat::Q4_0) ++st.pages_q4;
        else ++st.pages_tq3;
    }
    return st;
}

} // namespace kv
} // namespace vegajet
