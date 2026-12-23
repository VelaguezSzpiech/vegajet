// vj_rope_complex_yarn.hpp
//
// DS41-1214 rotary embedding reference (header-only, host C++17 and HIP/CUDA device-callable).
// Guards Landmine L10: DS41 rotates ADJACENT element pairs as complex numbers; Hy4 rotates split-half.
// A drafter reading the target's rope cache in the other layout gave mean_accept 0.48.
//
// Mirrors the checkpoint's inference/model.py:
//   precompute_freqs_cis  (L369-389)  frequency table + YaRN ramp
//   apply_rotary_emb      (L392-407)  view_as_complex(x.float().unflatten(-1, (-1, 2)))
//   Attention.forward     (L766-792)  rope on the last rope_head_dim entries of q and kv
//
// Bit-level mirroring: all frequency/angle math is float32 with the same operation order as torch.
// Build with -ffp-contract=off so the compiler does not fuse a*b+c into FMA.
//
// Layout decision (L10): kDs41RopeLayout = AdjacentPairComplex. The sliding-window cache, the
// compressed-KV cache and the DSpark block attention must all read this one layout.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define VJ_ROPE_HD __host__ __device__
#else
#define VJ_ROPE_HD
#endif

namespace ds41 {

enum class RopeLayout : uint8_t { AdjacentPairComplex = 0, SplitHalf = 1 };

// Cache / kernel layout for DS41. SplitHalf exists only as a negative control (see below).
inline constexpr RopeLayout kDs41RopeLayout = RopeLayout::AdjacentPairComplex;

struct RopeParams {
    int dim = 64;              // rope_head_dim (config.json: rope_head_dim = 64)
    float base = 10000.0f;     // rope_theta (sliding) or compress_rope_theta (compressed)
    int original_seq_len = 0;  // 0 disables YaRN (sliding layers); config original_seq_len = 65536
    float factor = 16.0f;      // rope_factor (config.json: 16)
    int beta_fast = 32;        // config.json: beta_fast
    int beta_slow = 1;         // config.json: beta_slow
};

// compress_ratio == 0 layers (model.py Attention.__init__: original_seq_len=0, rope_theta): no YaRN.
inline RopeParams ds41_sliding_rope(int dim = 64) {
    RopeParams p;
    p.dim = dim;
    p.base = 10000.0f;
    p.original_seq_len = 0;
    return p;
}

// compress_ratio > 0 layers (model.py: compress_rope_theta, original_seq_len, YaRN with rope_factor).
inline RopeParams ds41_compressed_rope(int dim = 64) {
    RopeParams p;
    p.dim = dim;
    p.base = 160000.0f;
    p.original_seq_len = 65536;
    p.factor = 16.0f;
    p.beta_fast = 32;
    p.beta_slow = 1;
    return p;
}

namespace detail {
inline constexpr double kPi = 3.14159265358979323846;
}

// model.py precompute_freqs_cis, frequency part only. Returns dim/2 float32 inverse frequencies.
inline std::vector<float> inv_freq(const RopeParams& p) {
    const int half = p.dim / 2;
    std::vector<float> freqs(static_cast<std::size_t>(half));
    for (int i = 0; i < half; ++i) {
        // torch: 1.0 / (base ** (torch.arange(0, dim, 2, float32) / dim))
        const float e = static_cast<float>(2 * i) / static_cast<float>(p.dim);
        freqs[static_cast<std::size_t>(i)] = 1.0f / std::pow(p.base, e);
    }
    if (p.original_seq_len > 0) {
        const double orig = static_cast<double>(p.original_seq_len);
        const double bse = static_cast<double>(p.base);
        // the dim whose wavelength completes `rotations` turns over the training context
        auto corrected_dim = [&](double rotations) {
            return static_cast<double>(p.dim) * std::log(orig / (rotations * 2.0 * detail::kPi)) /
                   (2.0 * std::log(bse));
        };
        const int low = std::max(static_cast<int>(std::floor(corrected_dim(static_cast<double>(p.beta_fast)))), 0);
        const int high = std::min(static_cast<int>(std::ceil(corrected_dim(static_cast<double>(p.beta_slow)))),
                                  p.dim - 1);
        const int span = high - low;
        const float denom = span >= 1 ? static_cast<float>(span) : 1e-3f;  // max(high - low, 1e-3)
        for (int i = 0; i < half; ++i) {
            float ramp = (static_cast<float>(i) - static_cast<float>(low)) / denom;
            ramp = std::min(std::max(ramp, 0.0f), 1.0f);  // .clamp(0, 1)
            const float smooth = 1.0f - ramp;
            float& f = freqs[static_cast<std::size_t>(i)];
            // freqs / factor * (1 - smooth) + freqs * smooth, same order as torch
            f = f / p.factor * (1.0f - smooth) + f * smooth;
        }
    }
    return freqs;
}

// cos/sin table [max_pos][dim/2]: torch.polar(1, outer(arange(max_pos), freqs)), float32.
struct RopeTable {
    int dim = 0;
    int half = 0;
    int max_pos = 0;
    std::vector<float> cos_;
    std::vector<float> sin_;
};

inline RopeTable build_table(const RopeParams& p, int max_pos) {
    RopeTable t;
    t.dim = p.dim;
    t.half = p.dim / 2;
    t.max_pos = max_pos;
    const std::vector<float> f = inv_freq(p);
    const std::size_t n = static_cast<std::size_t>(max_pos) * static_cast<std::size_t>(t.half);
    t.cos_.resize(n);
    t.sin_.resize(n);
    for (int pos = 0; pos < max_pos; ++pos) {
        for (int i = 0; i < t.half; ++i) {
            // torch.outer: int64 position promoted to float32, then one fp32 multiply
            const float angle = static_cast<float>(pos) * f[static_cast<std::size_t>(i)];
            const std::size_t k = static_cast<std::size_t>(pos) * static_cast<std::size_t>(t.half) +
                                  static_cast<std::size_t>(i);
            t.cos_[k] = std::cos(angle);
            t.sin_[k] = std::sin(angle);
        }
    }
    return t;
}

// One rope slice of `half` complex numbers stored as adjacent pairs (x[2i], x[2i+1]).
// Forward: (x0 + i x1) * (c + i s). Inverse: conj(freqs), i.e. s -> -s (model.py apply_rotary_emb inverse=True).
VJ_ROPE_HD inline void rotate_adjacent(float* x, const float* cs, const float* sn, int half, bool inverse) {
    for (int i = 0; i < half; ++i) {
        const float x0 = x[2 * i];
        const float x1 = x[2 * i + 1];
        const float c = cs[i];
        const float s = inverse ? -sn[i] : sn[i];
        x[2 * i] = x0 * c - x1 * s;
        x[2 * i + 1] = x0 * s + x1 * c;
    }
}

// Rotate the last `rope_dim` entries of one vector (model.py: q[..., -rd:], kv[..., -rd:]).
// head_vec points at the start of a head_dim-long vector.
VJ_ROPE_HD inline void rotate_tail_at(float* head_vec, int head_dim, const float* cos_row, const float* sin_row,
                                      int rope_dim, bool inverse) {
    rotate_adjacent(head_vec + (head_dim - rope_dim), cos_row, sin_row, rope_dim / 2, inverse);
}

// Host helper: x is [rows, heads, head_dim] (contiguous). Row r uses absolute position pos[r] for all heads.
// Covers sliding q/kv (pos = start_pos + s) and compressed latents (explicit group positions).
inline void apply_rotary_emb_at(float* x, int rows, int heads, int head_dim, const RopeTable& t, const int* pos,
                                bool inverse = false) {
    for (int r = 0; r < rows; ++r) {
        const std::size_t off = static_cast<std::size_t>(pos[r]) * static_cast<std::size_t>(t.half);
        for (int h = 0; h < heads; ++h) {
            float* v = x + (static_cast<std::size_t>(r) * static_cast<std::size_t>(heads) +
                            static_cast<std::size_t>(h)) * static_cast<std::size_t>(head_dim);
            rotate_tail_at(v, head_dim, t.cos_.data() + off, t.sin_.data() + off, t.dim, inverse);
        }
    }
}

// Compressed-KV position rules from model.py Attention._compress_kv (L744-761).
// Prefill: latent group j is rotated at position j * ratio (freqs_cis[: n : ratio]).
inline int compressed_prefill_position(int group, int ratio) { return group * ratio; }
// Decode: the single new latent is rotated at start_pos + 1 - ratio.
inline int compressed_decode_position(int start_pos, int ratio) { return start_pos + 1 - ratio; }

// NEGATIVE CONTROL ONLY, never used by DS41: Hy4 split-half rotation (x[i], x[i + half]).
// The unit test asserts this differs from the adjacent-pair result, so a silent layout swap is detectable.
VJ_ROPE_HD inline void rotate_split_half_negative_control(float* x, const float* cs, const float* sn, int half,
                                                          bool inverse) {
    for (int i = 0; i < half; ++i) {
        const float x0 = x[i];
        const float x1 = x[i + half];
        const float c = cs[i];
        const float s = inverse ? -sn[i] : sn[i];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

}  // namespace ds41
