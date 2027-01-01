// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/q4/q4_abi.hpp"
#include "tools/q4/lastkv/abi.hpp"
#include "tools/q4/lastkv/layout.hpp"
struct LastKVStep {
    vegajet::q4::FullAttnKA attn;
    LastKVConsumerArgs w;
};
