// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_ffn_abi.hpp"
namespace vegajet::hy41 {
// Prefix stays Q8Args for args_burst. Consumer is SiteKA with fn = workspace.
struct PrefoldKA : Q8Args { uint64_t fn, streams, post, workspace; };
constexpr unsigned kPrefoldRows=8*kCells, kPrefoldBytes=16*kPrefoldRows;
static_assert(sizeof(PrefoldKA)==232 && kCells==1024 && kDim==3*kCells);
}
