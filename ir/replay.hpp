// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/cpu.hpp"
#include <filesystem>

namespace universal {
// norm_rtol > 0 also accepts |a-e| <= norm_rtol * max|e| over the element's row (first dimension): the bound for
// comparing two implementations whose reductions run in different orders (cancelling terms make |e| meaningless).
struct CompareOptions { bool bit_exact = false; double atol = 1e-5, rtol = 1e-5, norm_rtol = 0; };
struct Comparison {
    bool equal = true;
    uint64_t first_index = 0;
    double actual = 0, expected = 0, max_abs = 0, max_relative = 0, rms = 0;
};
// Raw little-endian IEEE F32 or U32, shape supplied by the graph. Exact byte
// length required; non-finite floats rejected. Effects cannot be persisted.
CpuTensor load_tensor(const ValueDesc&, const std::filesystem::path&);
void save_tensor(const ValueDesc&, const CpuTensor&, const std::filesystem::path&);
Comparison compare_tensor(const ValueDesc&, const CpuTensor& actual,
                          const CpuTensor& expected, CompareOptions);
struct ReplayResult {
    bool equal = true;
    size_t compared = 0;
    std::string first_mismatch;
};
// Every node output must have a golden, including integer route IDs. Check in
// graph execution order (not value ID order), returning the first bad tensor.
// This stateless capture entry point deliberately refuses stateful graphs.
ReplayResult replay(const Graph&, const CpuBindings&, const CpuBindings& golden,
                    CompareOptions);
} // namespace universal
