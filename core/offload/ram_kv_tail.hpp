// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_cache.hpp"
#include <limits>

namespace vegajet::ram {
// One exclusive, contiguous, monotonically written KV plane. Not for rings,
// paged layouts or interleaved rows. Pass the entire plane; base is row zero,
// prefix_tokens covers every row already written (including padding). Use separate planes for latent and index data.
class KvTail {
    uintptr_t base;
    uint32_t rank;
    size_t tail, stride, ratio, reserved;
  public:
    KvTail(Slot plane, size_t row_bytes, size_t tokens_per_row, size_t prefix_tokens)
        : base(uintptr_t(plane.data)), rank(plane.rank), tail(plane.bytes),
          stride(row_bytes), ratio(tokens_per_row), reserved(prefix_tokens) {}
    KvTail(const KvTail&) = delete;
    // Build before creating Links or Cache. Count all slots for fence indices;
    // keep ordinary slots for full context and every speculative transfer.
    Result append(std::vector<Slot>& slots,size_t bytes) {
        return allocate(bytes,[&](Slot slot){slots.push_back(slot);return Result::ok;});
    }
    template<class Copy>
    Result preload(Cache& cache, Key k, size_t bytes, Copy copy) {
        return allocate(bytes,[&](Slot slot){return cache.lend(k,slot,slot.safe_tokens,copy);});
    }
  private:
    template<class Place>
    Result allocate(size_t bytes,Place place) {
        constexpr auto max = std::numeric_limits<uintptr_t>::max();
        if (!base || !stride || !ratio || !bytes || tail > max-base || rank==any_rank) return Result::invalid;
        if (tail < bytes) return Result::busy;
        uintptr_t va = (base+tail-bytes) & ~uintptr_t(255);
        if (va < base) return Result::busy;
        size_t rows = (va-base)/stride;
        if (rows > max/ratio) return Result::invalid;
        size_t safe_tokens = rows*ratio;
        if (safe_tokens==SIZE_MAX) return Result::invalid;
        if (safe_tokens < reserved) return Result::busy;
        auto status = place(Slot{rank,reinterpret_cast<void*>(va),bytes,safe_tokens});
        if (status == Result::ok) tail = va-base;
        return status;
    }
};
} // namespace vegajet::ram
