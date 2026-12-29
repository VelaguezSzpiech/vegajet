// SPDX-License-Identifier: AGPL-3.0-only
// CPU candidate for one GDP head after conv, L2 normalization and gating.
// Keep decay, normalized keys and the applied v residuals. Replaying a residual
// skips the corresponding prediction dot product. Never reorder the updates.
// Compile with -ffp-contract=off to compare explicit FMAs with the HIP emulator.
#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include "core/m5n_gdp_reference.hpp"

namespace vegajet::m5n {
template <unsigned Window = 16>
class GdpReplay {
public:
    using State = std::array<float, kStateElems>;
    using Output = std::array<float, kV>;
    // Same prepared row layout as vj_m5n_gdp_prep, excluding padding.
    using Input = std::array<float, kConvPerHead + 1 + kH>;
    static constexpr unsigned max_verify = kRing - kTaps + 1;
    static_assert(Window > 0);

private:
    struct Update {
        float decay;
        float keys[kH][kQK];
        float residual[kH][kV];
    };
    // A verification batch can straddle the flush point. Reserve enough
    // extra entries to avoid overwriting a still-reachable checkpoint.
    static constexpr unsigned capacity = Window + max_verify - 1;
    State base{};
    Update log[capacity]{};
    unsigned start = 0, committed = 0, pending = 0;

    static float dot(const float* s, const float* k) {
        // recur<2> uses 16 lanes per row and XOR shuffles 1, 2, 4, 8.
        float partial[16]{};
        for (unsigned i = 0; i < kQK; ++i)
            partial[i / 8] = std::fma(s[i], k[i], partial[i / 8]);
        for (unsigned d = 1; d < 16; d *= 2)
            for (unsigned i = 0; i < 16; i += d * 2)
                partial[i] += partial[i + d];
        return partial[0];
    }
    static void apply(float* row, const Update& u, unsigned j, unsigned r) {
        const float g = j ? 1.f : u.decay;
        for (unsigned c = 0; c < kQK; ++c)
            row[c] = std::fma(u.residual[j][r], u.keys[j][c], g * row[c]);
    }
    void replay(State& state, unsigned n) const {
        for (unsigned t = 0; t < n; ++t) {
            const Update& u = log[(start + t) % capacity];
            for (unsigned r = 0; r < kV; ++r)
                for (unsigned j = 0; j < kH; ++j)
                    apply(state.data() + r * kQK, u, j, r);
        }
    }

public:
    static constexpr unsigned update_bytes = sizeof(Update);
    void reset(const State& state) {
        base = state;
        start = committed = pending = 0;
    }
    State snapshot() const {
        State s = base;
        replay(s, committed);
        return s;
    }
    // Materialize only once per batch. Caller owns the conv ring and must
    // rewind it to the same accepted token boundary as this recurrence.
    bool verify(const Input* in, unsigned count, Output* out) {
        if (pending || !in || !out || !count || count > max_verify) return false;
        State s = snapshot();
        for (unsigned t = 0; t < count; ++t) {
            const auto& x = in[t];
            Update& u = log[(start + committed + t) % capacity];
            u.decay = x[kConvPerHead];
            for (unsigned j = 0; j < kH; ++j) {
                std::copy_n(x.data() + (j + 1) * kQK, kQK, u.keys[j]);
                const float g = j ? 1.f : u.decay;
                const float beta = x[kConvPerHead + 1 + j];
                const float* v = x.data() + (1 + kH) * kQK + j * kV;
                for (unsigned r = 0; r < kV; ++r) {
                    float* row = s.data() + r * kQK;
                    u.residual[j][r] = beta * (v[r] - g * dot(row, u.keys[j]));
                    apply(row, u, j, r);
                }
            }
            for (unsigned r = 0; r < kV; ++r)
                out[t][r] = dot(s.data() + r * kQK, x.data());
        }
        pending = count;
        return true;
    }
    bool accept(unsigned count) {
        if (!pending || count > pending) return false;
        committed += count;
        pending = 0;
        while (committed >= Window) {
            replay(base, Window);
            start = (start + Window) % capacity;
            committed -= Window;
        }
        return true;
    }
};
}  // namespace vegajet::m5n
