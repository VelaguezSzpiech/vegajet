// SPDX-License-Identifier: AGPL-3.0-only
// Only the stack wire format, shared by this runner and its own rebuilt kernel.
// Do not change the step ABI or mix this layout with another build's split.
#pragma once
#include "core/hy41_step_abi.hpp"
namespace vegajet::hy41 {
constexpr unsigned kSynthStack=1;
struct SynthGatherOne {
    ExchangeKA ex;
    uint64_t mine, y[3];
    uint32_t layer, kind;
};
struct SynthStackPush2KA {
    SynthGatherOne g;
    uint64_t stack, gate, x, out;
    uint32_t stack_rows, gate_rows, cgroups, replicated;
};
}
