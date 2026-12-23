#pragma once
#include <cstdint>

namespace vegajet::dspark_smart {
// Request-local. p[] is already sigmoid(logit), not the raw packed confidence.
class Policy {
    unsigned misses_ = 0, cooldown_ = 0;
public:
    // Always verify at least one proposal when room exists. On a miss streak
    // demand stronger survival, but never cap a uniformly strong new chain.
    uint32_t keep(const float* p, uint32_t n) const {
        double survival = 1.;
        bool strong = true;
        for (uint32_t j = 0; j < n; ++j) {
            if (!(p[j] >= .45f && p[j] <= 1.f)) return j ? j : 1;
            survival *= p[j];
            strong &= p[j] >= .85f;
            if (!strong && survival < (misses_ ? .40 : .25)) return j ? j : 1;
        }
        return n;
    }
    // A weak final slot cannot justify a second draft launch or a splice.
    static bool extend(const float* p, uint32_t n) {
        return n && p[n - 1] >= .70f && p[n - 1] <= 1.f;
    }
    void neural(float first, uint32_t accepted) {
        cooldown_ = 0;
        if (accepted || !(first >= 0.f && first < .25f)) { misses_ = 0; return; }
        if (misses_ < 2) ++misses_;
        if (misses_ == 2) cooldown_ = 2;
    }
    void suffix(uint32_t accepted) {
        if (accepted) misses_ = cooldown_ = 0;
    }
    bool take_cooldown() {
        if (!cooldown_) return false;
        --cooldown_;
        return true;
    }
};

// Optional post-splice depth governor for linear verification. Count *completed*
// offers, not k=0 roots. Two underfilled small verifies buy one M=2 trial;
// two wide verifies without any gain beyond the neural block buy one M=6 trial.
// A trial is censored evidence: return to the original policy on the next offer.
class DepthBackoff {
    static constexpr uint32_t block = 5;
    unsigned shallow_ = 0, dry_tails_ = 0;
    unsigned last_width_ = 0, prior_width_ = 0, narrow_gap_ = 0;
public:
    uint32_t keep(uint32_t offered) const {
        if (offered > block) return dry_tails_ >= 2 ? block : offered;
        // A newly widened offer has already survived the confidence gate.
        // Two shorter misses don't measure this recovery (e.g. 1,1 -> 3).
        return offered && shallow_ >= 2 && (offered <= last_width_ || offered <= prior_width_) ? 1u : offered;
    }
    void observe(uint32_t offered, uint32_t accepted) {
        if (!offered) return;
        prior_width_ = last_width_;
        last_width_ = offered;
        if (offered > block) {
            shallow_ = narrow_gap_ = 0;
            dry_tails_ = dry_tails_ < 2 && accepted <= block ? dry_tails_ + 1 : 0;
        } else {
            // Don't combine stale wide misses across an unrelated narrow span.
            if (dry_tails_ && ++narrow_gap_ >= 2) dry_tails_ = 0;
            // A full short prefix doesn't tell us that a deeper draft would fail.
            shallow_ = shallow_ < 2 && accepted < offered && accepted <= 1 ? shallow_ + 1 : 0;
        }
    }
};
} // namespace vegajet::dspark_smart
