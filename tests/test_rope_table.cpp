// SPDX-License-Identifier: AGPL-3.0-only
// core/rope_table against ggml's own rope arithmetic: the plain table is freq_base^(-2p/rot), linear divides by
// rope.scaling.factor, and YaRN is compared angle by angle with a direct transcription of
// ggml/src/ggml-cpu/ops.cpp (rope_yarn / rope_yarn_ramp / ggml_rope_cache_init) plus ggml.c
// ggml_rope_yarn_corr_dims for a few positions. Also: partial rotary (dimension_count < head_dim), the YaRN
// cos/sin magnitude llama.cpp resolves, and the degenerate widths ggml asserts against.
#include "core/rope_table.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace vegajet::blueprint;

namespace {

constexpr float kPi = 3.14159265358979323846f;

// ---- direct transcription of ggml's rope path (the oracle) --------------------------------------
float corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * std::log(n_ctx_orig / (n_rot * 2.0f * kPi)) / (2.0f * std::log(base));
}

void corr_dims(int n_dims, int n_ctx_orig, float base, float beta_fast, float beta_slow, float dims[2]) {
    const float start = corr_dim(n_dims, n_ctx_orig, beta_fast, base);  // truncate = false: llama.cpp never sets it
    const float end = corr_dim(n_dims, n_ctx_orig, beta_slow, base);
    dims[0] = std::max(0.0f, start);
    dims[1] = std::min(static_cast<float>(n_dims - 1), end);
}

float ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / std::max(0.001f, high - low);
    return 1 - std::min(1.0f, std::max(0.0f, y));
}

// ggml_rope_cache_init: theta starts at the position and is multiplied by theta_scale per pair; rope_yarn mixes the
// interpolated angle with the extrapolated one and scales cos/sin by mscale (1 here: the magnitude is checked apart).
struct Oracle {
    int rot = 64;
    float base = 10000.0f, freq_scale = 1.0f, ext = 0.0f;
    float corr[2] = {0.0f, 0.0f};

    static Oracle make(int rot, float base, float freq_scale, float ext, int n_ctx_orig, float beta_fast,
                       float beta_slow) {
        Oracle o;
        o.rot = rot;
        o.base = base;
        o.freq_scale = freq_scale;
        o.ext = ext;
        if (ext != 0.0f) corr_dims(rot, n_ctx_orig, base, beta_fast, beta_slow, o.corr);
        return o;
    }

    // The angle ggml rotates pair p by, for token position pos.
    std::vector<float> angles(double pos) const {
        std::vector<float> out;
        const float theta_scale = std::pow(base, -2.0f / static_cast<float>(rot));
        float theta = static_cast<float>(pos);
        for (int i0 = 0; i0 < rot; i0 += 2) {
            const float theta_interp = freq_scale * theta;
            float angle = theta_interp;
            if (ext != 0.0f) {
                const float ramp_mix = ramp(corr[0], corr[1], i0) * ext;
                angle = theta_interp * (1 - ramp_mix) + theta * ramp_mix;
            }
            out.push_back(angle);
            theta *= theta_scale;
        }
        return out;
    }
};

bool close_rel(float a, float b, double tol) { return std::fabs(double(a) - double(b)) <= tol * (1.0 + std::fabs(double(b))); }

Dims dims_with(float base, const char* type, float scale, uint32_t rot, uint32_t orig_ctx = 0) {
    Dims d;
    d.rope_base = base;
    d.rope_scaling_type = type;
    d.rope_scale = scale;
    d.rope_dims = rot;
    d.rope_orig_ctx = orig_ctx;
    return d;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    // ---- 1. no scaling: freq_base^(-2p/rot), full rotary (rope_dims = 0 -> head_dim) -------------
    {
        const Dims d = dims_with(10000.0f, "", 1.0f, 0);
        VJ_CHECK(rope_rot_dims(d, 64) == 64);
        const std::vector<float> f = rope_inv_freq(d, 64);
        VJ_CHECK(f.size() == 32);
        VJ_CHECK(f[0] == 1.0f);
        for (uint32_t p = 0; p < f.size(); ++p) {
            const double want = std::pow(10000.0, -2.0 * p / 64.0);
            VJ_CHECK(close_rel(f[p], static_cast<float>(want), 1e-5));
        }
        std::printf("  10000^-2p/64: f[0]=%.9g f[1]=%.9g f[31]=%.9g\n", f[0], f[1], f[31]);
    }
    // ---- 2. a different base, and partial rotary (rope.dimension_count < head_dim) ----------------
    {
        const Dims d = dims_with(10000000.0f, "", 1.0f, 64);
        VJ_CHECK(rope_rot_dims(d, 256) == 64);
        const std::vector<float> f = rope_inv_freq(d, 256);
        VJ_CHECK(f.size() == 32);  // 64 rotary dims out of a 256-wide head, not 128 entries
        for (uint32_t p = 0; p < f.size(); ++p) {
            const double want = std::pow(1e7, -2.0 * p / 64.0);
            VJ_CHECK(close_rel(f[p], static_cast<float>(want), 1e-5));
        }
        std::printf("  partial rotary 64/256 at base 1e7: %zu entries, f[1]=%.9g\n", f.size(), f[1]);
    }
    // ---- 3. linear scaling divides the table by rope.scaling.factor -------------------------------
    {
        const std::vector<float> plain = rope_inv_freq(dims_with(10000.0f, "", 1.0f, 0), 64);
        const std::vector<float> linear = rope_inv_freq(dims_with(10000.0f, "linear", 4.0f, 0), 64);
        VJ_CHECK(linear.size() == plain.size());
        for (size_t p = 0; p < plain.size(); ++p) VJ_CHECK(close_rel(linear[p], plain[p] / 4.0f, 1e-5));
        // "none" ignores a stored factor, exactly like llama-context.cpp forcing freq_scale = 1.
        const std::vector<float> none = rope_inv_freq(dims_with(10000.0f, "none", 4.0f, 0), 64);
        for (size_t p = 0; p < plain.size(); ++p) VJ_CHECK(close_rel(none[p], plain[p], 1e-6));
        std::printf("  linear x4: f[1]=%.9g (plain %.9g); type none ignores the factor\n", linear[1], plain[1]);
    }
    // ---- 4. YaRN against the transcription, for a few positions -----------------------------------
    {
        const float base = 10000.0f, scale = 4.0f, beta_fast = 32.0f, beta_slow = 1.0f;
        const int orig = 4096, rot = 64;
        Dims d = dims_with(base, "yarn", scale, 0, static_cast<uint32_t>(orig));
        d.yarn_beta_fast = beta_fast;
        d.yarn_beta_slow = beta_slow;
        const std::vector<float> f = rope_inv_freq(d, 64);
        VJ_CHECK(f.size() == 32);
        const Oracle o = Oracle::make(rot, base, 1.0f / scale, 1.0f, orig, beta_fast, beta_slow);
        const uint32_t positions[] = {0, 1, 17, 255, 4095};
        double worst_rel = 0.0, worst_abs = 0.0;
        for (uint32_t pos : positions) {
            const std::vector<float> want = o.angles(pos);
            VJ_CHECK(want.size() == f.size());
            for (size_t p = 0; p < f.size(); ++p) {
                const float got = static_cast<float>(pos) * f[p];
                // The same angle up to float rounding. ggml chains theta = pos * theta_scale^p; the table chains
                // theta_scale^p from 1.0f and multiplies by pos at the end, so both sides accumulate the same 32
                // products and agree to a few ulps per pair - never to the last bit, and not absolutely: at
                // pos 4095 an angle of ~4e3 carries ~4 ulps of ~2.4e-4 rad.
                const double err = std::fabs(double(got) - double(want[p]));
                const double rel = want[p] != 0.0f ? err / std::fabs(double(want[p])) : err;
                worst_rel = std::max(worst_rel, rel);
                worst_abs = std::max(worst_abs, err);
                VJ_CHECK(rel <= (f.size() + 4) * FLT_EPSILON);  // 32 pairs: <= 36 eps of relative error
                // cos/sin follow the angle exactly (they are 1-Lipschitz), so the phase difference is the bound.
                VJ_CHECK(std::fabs(std::cos(got) - std::cos(want[p])) <= 2.0 * err + 1e-6);
            }
        }
        std::printf("  yarn angles vs ggml: worst relative %.3g (%.1f eps), worst absolute %.3g rad over %zu pairs\n",
                    worst_rel, worst_rel / FLT_EPSILON, worst_abs, f.size());
        // The correction leaves the first pair extrapolated (ramp = 1) and the last pairs interpolated (ramp = 0).
        const std::vector<float> plain = rope_inv_freq(dims_with(base, "", 1.0f, 0), 64);
        VJ_CHECK(close_rel(f[0], 1.0f, 0.0));
        VJ_CHECK(close_rel(f[31], plain[31] / scale, 1e-5));
        std::printf("  yarn x4 orig 4096: f[0]=%.9g f[1]=%.9g f[31]=%.9g, 5 positions match the ggml transcription\n",
                    f[0], f[1], f[31]);
    }
    // ---- 5. YaRN magnitude: rope.scaling.attn_factor x (get_mscale | yarn_attn_factor), 1 otherwise ---
    {
        const Dims plain = dims_with(10000.0f, "", 1.0f, 0);
        VJ_CHECK(rope_mscale(plain, 64) == 1.0f);
        VJ_CHECK(rope_mscale(dims_with(10000.0f, "linear", 4.0f, 0), 64) == 1.0f);
        Dims y = dims_with(10000.0f, "yarn", 4.0f, 0, 4096);
        const float want = 0.1f * std::log(4.0f) + 1.0f;  // get_mscale(4, mscale = 1)
        VJ_CHECK(std::fabs(rope_mscale(y, 64) - want) < 1e-6f);
        // With the mix on, llama.cpp replaces the file's yarn_attn_factor with get_mscale (llama-context.cpp calls
        // get_yarn_attn_factor, which overwrites it); only rope.scaling.attn_factor survives as a multiplier.
        y.yarn_attn_factor = 2.0f;
        VJ_CHECK(std::fabs(rope_mscale(y, 64) - want) < 1e-6f);
        y.rope_attn_factor = 2.0f;
        VJ_CHECK(std::fabs(rope_mscale(y, 64) - 2.0f * want) < 1e-6f);
        // An explicit ext_factor = 0 turns the mix off: yarn_attn_factor * rope.scaling.attn_factor.
        y.yarn_ext_factor = 0.0f;
        VJ_CHECK(rope_mscale(y, 64) == 4.0f);
        y.rope_attn_factor = 1.0f;
        VJ_CHECK(rope_mscale(y, 64) == 2.0f);
        // yarn.scaling without an original context: llama.cpp falls back to n_ctx_train (not in Dims), so the table
        // stays plain and the magnitude is not the YaRN one - documented, and not silently infinite.
        Dims nc = dims_with(10000.0f, "yarn", 4.0f, 0, 0);
        const std::vector<float> g = rope_inv_freq(nc, 64);
        const std::vector<float> plain_t = rope_inv_freq(dims_with(10000.0f, "", 1.0f, 0), 64);
        for (size_t p = 0; p < g.size(); ++p) VJ_CHECK(close_rel(g[p], plain_t[p] / 4.0f, 1e-5));
        std::printf("  mscale: get_mscale(x4) = %.6f, x rope.scaling.attn_factor (1 -> %.6f, 2 -> %.6f)\n", want, want,
                    2.0f * want);
    }
    // ---- 6. degenerate widths ggml asserts against ------------------------------------------------
    {
        VJ_CHECK(rope_inv_freq(dims_with(10000.0f, "", 1.0f, 0), 0).empty());   // no head width, no rotary count
        VJ_CHECK(rope_inv_freq(dims_with(10000.0f, "", 1.0f, 0), 3).empty());   // odd rotary width
        VJ_CHECK(rope_inv_freq(dims_with(10000.0f, "", 1.0f, 1), 16).empty());  // 1 rotary dim
        VJ_CHECK(rope_rot_dims(dims_with(10000.0f, "", 1.0f, 512), 64) == 64);  // never wider than the head
    }
    std::printf("test_rope_table: none / linear / yarn tables, partial rotary, yarn magnitude, degenerate widths OK\n"
                "PASS\n");
    return 0;
}
