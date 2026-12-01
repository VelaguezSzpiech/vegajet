// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/planner.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct EnvGuard {
    std::string name;
    bool had_old = false;
    std::string old_val;

    explicit EnvGuard(const char* k) : name(k) {
        if (const char* v = std::getenv(k)) {
            had_old = true;
            old_val = v;
        }
    }
    ~EnvGuard() {
        if (had_old) {
            ::setenv(name.c_str(), old_val.c_str(), 1);
        } else {
            ::unsetenv(name.c_str());
        }
    }
    void set(const char* v) { ::setenv(name.c_str(), v, 1); }
    void unset() { ::unsetenv(name.c_str()); }
};

} // namespace

int main() {
    try {
        using namespace vegajet;
        using namespace vegajet::planning;
        using status::ErrorCode;

        EnvGuard env("VEGAJET_PLANNER_HEADROOM_MIB");
        env.unset();

        require(kDefaultRuntimeHeadroomMiB == 256, "default runtime headroom is 256 MiB");
        require(kShardAlignmentBytes == (2ull << 20), "shard alignment quantum is 2 MiB");

        HwProfile hw1;
        require(!inventory("mi50-32", hw1), "single mi50-32 inventory");
        const uint64_t expected_1gpu = (256ull + 2ull) * 1024ull * 1024ull;
        require(compute_runtime_headroom_bytes(hw1) == expected_1gpu,
                "1-GPU default headroom includes 256 MiB + 2 MiB alignment slack");

        // Borderline dense model: 30 MB below the raw (32.0 - 1.6 = 30.4 GB) capacity.
        // At VJ_Q4_DOT8 (4.5 bpw, quality 0.985), size_gb = total_billion * 4.5 / 8.0.
        ModelBudget tight_dense;
        tight_dense.name = "tight-dense-30mb-margin";
        tight_dense.total_billion = (30.4 - 0.030) * 8.0 / 4.5;
        tight_dense.active_billion = tight_dense.total_billion;
        tight_dense.layers = 64;
        tight_dense.experts = 0;
        tight_dense.topk = 0;
        tight_dense.expert_fraction = 0.0;
        tight_dense.kv_kib_per_token = 0.0;
        tight_dense.source_max_bpw = 4.5;

        Options default_opts;
        default_opts.context_tokens = 1024;
        default_opts.quality_floor = 0.98;
        default_opts.speed_floor = 0.90;

        // With default runtime headroom, a model within 30 MB of card capacity MUST be rejected.
        const Plan rejected = solve(tight_dense, hw1, default_opts);
        require(!rejected.meets_estimated_targets(),
                "borderline model within 30 MB of capacity must not report fits");
        require(rejected.error.code == ErrorCode::NoPlan,
                "borderline model rejected with NoPlan");
        require(rejected.runtime_headroom_bytes == expected_1gpu,
                "plan exposes runtime_headroom_bytes");

        // Disabling extra headroom (0 MiB) proves the rejection came specifically from headroom.
        Options raw_opts = default_opts;
        raw_opts.runtime_headroom_mib = 0;
        const Plan raw_fit = solve(tight_dense, hw1, raw_opts);
        require(raw_fit.meets_estimated_targets(),
                "same model fits only when runtime headroom is explicitly set to 0");
        require(raw_fit.runtime_headroom_bytes == 0,
                "explicit 0 MiB override reports 0 runtime_headroom_bytes");

        // A model with comfortable margin (1.0 GB below raw capacity) still fits with default headroom.
        ModelBudget comfortable = tight_dense;
        comfortable.total_billion = (30.4 - 1.0) * 8.0 / 4.5;
        comfortable.active_billion = comfortable.total_billion;
        const Plan ok_plan = solve(comfortable, hw1, default_opts);
        require(ok_plan.meets_estimated_targets(), "comfortable model fits with default headroom");
        require(ok_plan.runtime_headroom_bytes == expected_1gpu, "comfortable plan reports headroom");
        require(ok_plan.prediction && ok_plan.prediction->vram_used <= ok_plan.usable_vram_gb,
                "vram_used stays within headroom-adjusted usable_vram_gb");

        // Environment override VEGAJET_PLANNER_HEADROOM_MIB + Options precedence.
        env.set("512");
        require(resolve_runtime_headroom_mib() == 512, "env override parsed");
        const uint64_t expected_512 = (512ull + 2ull) * 1024ull * 1024ull;
        require(compute_runtime_headroom_bytes(hw1) == expected_512, "env override applied to bytes");
        Options explicit_opts;
        explicit_opts.runtime_headroom_mib = 128;
        require(resolve_runtime_headroom_mib(explicit_opts) == 128,
                "Options::runtime_headroom_mib overrides env var");

        // Invalid env values safely fall back to default.
        env.set("not-a-number");
        require(resolve_runtime_headroom_mib() == kDefaultRuntimeHeadroomMiB,
                "malformed env falls back to default");
        env.set("-64");
        require(resolve_runtime_headroom_mib() == kDefaultRuntimeHeadroomMiB,
                "negative env falls back to default");
        env.unset();

        // Multi-GPU per-shard alignment rounding: 1 MiB rounds up to 2 MiB + 2 MiB slack = 4 MiB/shard.
        HwProfile hw3;
        require(!inventory("mi50-32:3", hw3), "3x mi50-32 inventory");
        Options tiny_headroom;
        tiny_headroom.runtime_headroom_mib = 1;
        const uint64_t expected_3gpu_tiny = 3ull * (2ull * kShardAlignmentBytes);
        require(compute_runtime_headroom_bytes(hw3, tiny_headroom) == expected_3gpu_tiny,
                "per-shard alignment rounding scales across all shards");

        std::cout << "PASS: planner runtime VRAM headroom, 30 MB boundary rejection, env override, shard alignment\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
