// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/quant_unpackers.hpp"
#include "vegajet/offload.hpp"
#include <functional>
#include <vector>

namespace vegajet::offload::cold {
enum class Isa { Auto, Scalar, Avx2, Avx512 };
bool available(Isa isa);
Isa dispatch();
// Borrowed, row-major GGML blocks. MoeOffload itself stages opaque bytes; callers
// supply tensor formats. Existing offload::Matrix Q4_0 also remains supported.
struct Matrix {
    GgmlType type = GgmlType::Q4_K;
    const uint8_t* data = nullptr;
    size_t bytes = 0, rows = 0, cols = 0;
};
// Q4_K, Q8_0 and Q4_0. Invalid shape/unsupported ISA throws invalid_argument.
// SIMD has a different reduction order: |error| <= 2e-5 * sum(abs(w*x))
// for finite, non-overflowing input. No full-matrix FP32 materialization.
float dot(GgmlType type, const void* weights, size_t bytes, const float* x,
          size_t cols, Isa isa = Isa::Auto);
void gemv(Matrix matrix, const float* x, float* y, Isa isa = Isa::Auto);
// Borrowed biases and activation follow the revision-3 WeightsView proposal.
struct FfnOptions {
    cut::BiasView gate_bias{}, up_bias{}, down_bias{};
    cut::ActivationDesc activation{};
};
// Owning, unweighted result; gate/up: [F,D], down: [D,F]. Default SwiGLU
// preserves the old arithmetic. Optional down bias is added BEFORE route weighting.
// Malformed/unsupported options throw invalid_argument, like matrix validation.
std::vector<float> ffn(Matrix gate, Matrix up, Matrix down, const std::vector<float>& x, Isa isa = Isa::Auto,
                       const FfnOptions& options = {});

// Single-threaded, non-reentrant bounded FIFO. Owns mlock'ed pages (no silent pageable fallback).
// CPU pinning is NOT KFD registration. Return callback is synchronous: true means
// the copy has COMPLETED; false/throw retains the head and applies backpressure.
// Async SDMA adapters must wait on their completion before returning true.
class PinnedRing {
public:
    using Return = std::function<bool(uint64_t, const float*, size_t)>;
    PinnedRing(size_t slots, size_t elements);
    ~PinnedRing();
    PinnedRing(const PinnedRing&) = delete;
    PinnedRing& operator=(const PinnedRing&) = delete;
    bool push(uint64_t id, const float* data, size_t elements);
    bool return_one(const Return& callback);
    size_t size() const { return size_; }
    bool pinned() const { return arena_ != nullptr; }
private:
    struct Slot { uint64_t id = 0; size_t elements = 0; };
    std::vector<Slot> slots_;
    float* arena_ = nullptr;
    size_t elements_, bytes_, head_ = 0, size_ = 0;
};
} // namespace vegajet::offload::cold
