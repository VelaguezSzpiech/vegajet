// SPDX-License-Identifier: AGPL-3.0-only
// Unit test for the VJ_DS41_TAG_MRI aggregation/conversion math (core/ds41_tag_mri.hpp).
// CPU only: no device, no /dev/kfd, no gpuq. Verifies the 25 MHz tick -> us/ms conversion, per-kernel delta
// aggregation, deterministic descending sort, percentage/us-per-call formatting and the 2048-stamp buffer bound.
#include "core/ds41_tag_mri.hpp"
#include "tests/test_common.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace vegajet::ds41tagmri;

int main() {
    // 25 MHz gfx906 s_memrealtime: 1 tick = 0.04 us, 25,000 ticks = 1 ms.
    VJ_CHECK(ticks_to_us(0) == 0.0);
    VJ_CHECK(ticks_to_us(1) == 0.04);
    VJ_CHECK(ticks_to_us(25) == 1.0);
    VJ_CHECK(ticks_to_us(1000) == 40.0);
    VJ_CHECK(ticks_to_ms(25000) == 1.0);
    VJ_CHECK(ticks_to_ms(736000) == 29.44);
    VJ_CHECK(kMaxStamps == 2048u);

    // Empty input is valid and formats an empty table.
    {
        const TagAggregate agg = aggregate_stamps(nullptr, nullptr, 0);
        VJ_CHECK(agg.total_ticks == 0 && agg.sum_delta_ticks == 0 && agg.groups.empty());
        const std::string line = format_tag_mri_line(6u, agg);
        VJ_CHECK(line == "[vj-tag-mri] rank0 step pos=6 total=0.000ms (sum_deltas=0.000ms)");
    }

    // stamps[0] before dispatch 0; stamps[i+1] after dispatch i.
    // deltas: A 500 ticks (20 us), B 1000 (40 us), A 1500 (60 us), C 1000 (40 us).
    // A total 2000 ticks (80 us, 2 calls), B/C tied at 1000 ticks -> name order B before C.
    {
        const std::vector<uint64_t> stamps{1000, 1500, 2500, 4000, 5000};
        const std::vector<std::string> labels{"gemv_q8", "attn_csa", "gemv_q8", "k7_moe"};
        const TagAggregate agg = aggregate_stamps(stamps.data(), labels.data(), labels.size());
        VJ_CHECK(agg.total_ticks == 4000u);      // 5000 - 1000
        VJ_CHECK(agg.sum_delta_ticks == 4000u);  // 500 + 1000 + 1500 + 1000
        VJ_CHECK(agg.groups.size() == 3u);
        VJ_CHECK(agg.groups[0].name == "gemv_q8" && agg.groups[0].count == 2u && agg.groups[0].ticks == 2000u);
        VJ_CHECK(agg.groups[1].name == "attn_csa" && agg.groups[1].count == 1u && agg.groups[1].ticks == 1000u);
        VJ_CHECK(agg.groups[2].name == "k7_moe" && agg.groups[2].count == 1u && agg.groups[2].ticks == 1000u);
        VJ_CHECK(ticks_to_ms(agg.total_ticks) == 0.16);
        const std::string line = format_tag_mri_line(6u, agg);
        const std::string want =
            "[vj-tag-mri] rank0 step pos=6 total=0.160ms (sum_deltas=0.160ms)"
            " | gemv_q8(2x) = 0.080ms (40.0 us/call, 50.0%)"
            " | attn_csa(1x) = 0.040ms (40.0 us/call, 25.0%)"
            " | k7_moe(1x) = 0.040ms (40.0 us/call, 25.0%)";
        VJ_CHECK(line == want);
        if (line != want) std::printf("got:  %s\nwant: %s\n", line.c_str(), want.c_str());
    }

    // 25 MHz x 29.44 ms-style scale: 736 dispatches, each 40 us (1000 ticks) -> 29.440 ms total.
    {
        std::vector<uint64_t> stamps;
        std::vector<std::string> labels(736, "vj_ds41_csa_attn");
        stamps.reserve(737);
        for (uint64_t i = 0; i <= 736; ++i) stamps.push_back(1000 + i * 1000);
        const TagAggregate agg = aggregate_stamps(stamps.data(), labels.data(), labels.size());
        VJ_CHECK(agg.total_ticks == 736u * 1000u);
        VJ_CHECK(agg.sum_delta_ticks == 736u * 1000u);
        VJ_CHECK(agg.groups.size() == 1u);
        VJ_CHECK(agg.groups[0].count == 736u && agg.groups[0].ticks == 736u * 1000u);
        const std::string line = format_tag_mri_line(6u, agg);
        VJ_CHECK(line.find("vj_ds41_csa_attn(736x) = 29.440ms (40.0 us/call, 100.0%)") != std::string::npos);
    }

    // Non-monotonic/partial stamps: negative deltas clamp to 0, total clamps to 0 when the last is before first.
    {
        const std::vector<uint64_t> stamps{1000, 2000, 1500, 1700};
        const std::vector<std::string> labels{"a", "b", "c"};
        const TagAggregate agg = aggregate_stamps(stamps.data(), labels.data(), labels.size());
        VJ_CHECK(agg.total_ticks == 700u);       // 1700 - 1000
        VJ_CHECK(agg.sum_delta_ticks == 1200u);  // 1000 + 0 + 200
        VJ_CHECK(agg.groups[0].name == "a" && agg.groups[0].ticks == 1000u);
        const std::vector<uint64_t> back{500, 400};
        const std::vector<std::string> one{"x"};
        const TagAggregate agg2 = aggregate_stamps(back.data(), one.data(), one.size());
        VJ_CHECK(agg2.total_ticks == 0u && agg2.sum_delta_ticks == 0u);
        VJ_CHECK(format_tag_mri_line(0u, agg2).find("total=0.000ms (sum_deltas=0.000ms)") != std::string::npos);
    }

    // 2048-stamp buffer boundary: max launches = 2047 -> 2048 stamps; 2048 launches would need 2049.
    VJ_CHECK(2047u + 1u == kMaxStamps);
    VJ_CHECK(2048u + 1u > kMaxStamps);

    std::printf("test_ds41_tag_mri: PASS\n");
    return 0;
}
