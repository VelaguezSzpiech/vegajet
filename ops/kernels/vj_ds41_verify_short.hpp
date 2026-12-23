// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vj_ds41_verify_sol_v2.hpp"
#include "vj_ds41_verify_micro_batch.hpp"
namespace vjshort {
struct Args {
    vjsol::DualArgs dense;
    uint64_t counter;
    vjmicro::Args rms;
};
static_assert(sizeof(Args) == 272 && offsetof(Args, counter) == 104);
inline constexpr unsigned offset = 128; // HC counters below, combine_rq at 192
inline constexpr const char* rms[] = {"vj_verify_short_rms1", "vj_verify_short_rms2"};
inline constexpr const char* rq = "vj_ds41_verify_short_rq";
} // namespace vjshort
