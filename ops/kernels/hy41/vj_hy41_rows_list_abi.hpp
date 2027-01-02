// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/hy41/vj_hy41_down_rows_abi.hpp"
namespace vegajet::hy41 {
struct alignas(8) RowsListKA { uint64_t ids, list, status; uint32_t rows, experts; };   // ids: u32[rows][16], list: DownList, status: u32 of the step
static_assert(sizeof(RowsListKA) == 32);
}
