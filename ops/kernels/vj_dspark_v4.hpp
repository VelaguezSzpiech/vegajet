// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vj_dspark_ultra_v3.hpp"
#include "vj_dspark_woa.hpp"

namespace vjdsparkv4 {
namespace ds = vjdsparkstraight;
struct Batch { uint64_t table; uint32_t n, pad; };
struct Qkv {
    ds::DenseArgs q, kv;
    uint64_t norms, arrived;
};
struct Router { Batch route, logits; uint64_t arrived; };
struct Woa { VjDsparkWoa dense; ds::QuantArgs quant; };
struct Head { Batch collapse; ds::NormArgs norm; };
struct Lookup { Batch pre, embed; };
static_assert(sizeof(Qkv)==368 && sizeof(Router)==40 && sizeof(Woa)==264 &&
              sizeof(Head)==272 && sizeof(Lookup)==32);
inline constexpr const char* objects[] = {
    "vj_dspark_v4_attention.hsaco", "vj_dspark_v4_woa.hsaco", "vj_dspark_v4_ob.hsaco",
    "vj_dspark_v4_gu.hsaco", "vj_dspark_v4_down.hsaco", "vj_dspark_v4_router.hsaco",
    "vj_dspark_v4_qkv.hsaco", "vj_dspark_v4_lookup.hsaco", "vj_dspark_v4_head.hsaco"
};
} // namespace vjdsparkv4
