// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
namespace vegajet::b6 {
struct Gate { uint64_t x,weight,logits; };
struct Top { uint64_t logits,bias,ids,weights; };
struct Seed { uint64_t anchor,mask,gate,fused,x,col; };
struct Silu { uint64_t gate,up,q,s; };
static_assert(sizeof(Gate)==24 && sizeof(Top)==32 && sizeof(Seed)==48 && sizeof(Silu)==32);
} // namespace vegajet::b6
