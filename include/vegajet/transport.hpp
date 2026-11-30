// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vegajet/error.hpp"
#include <cstddef>
namespace vegajet {
enum class TransportKind { None, Bar0P2p, Sdma, UserptrStaging, Xgmi };
// Later-phase collective adapter: synchronous completion, borrowed host FP32 buffers.
// All ranks call in identical order. allreduce sums in place; allgather writes
// rank_count * count floats in rank order. None is valid only for one rank.
class Transport {
public:
    virtual ~Transport() = default;
    virtual TransportKind kind() const = 0;
    virtual size_t rank_count() const = 0;
    virtual status::Error allreduce(float* values, size_t count) = 0;
    virtual status::Error allgather(const float* local, size_t count, float* gathered) = 0;
};
} // namespace vegajet
