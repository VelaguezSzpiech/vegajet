// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_iq1m_abi.hpp"
namespace vegajet::ds41_iq1m_abi {
// Flattened slot = grouped row * 6 + position after stable hot/cold sort.
// A singleton names itself twice. Never deduplicate output slots.
struct PrefillPair {
    uint16_t first,second;
};
struct PrefillPairArgs {
    uint64_t slots,x,ea,tasks;
    unsigned n_tasks,n_slots;
    float clamp;
    unsigned abi;
};
static_assert(sizeof(PrefillPair)==4 && sizeof(PrefillPairArgs)==48);
} // namespace vegajet::ds41_iq1m_abi
