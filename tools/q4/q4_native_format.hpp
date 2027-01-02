// SPDX-License-Identifier: AGPL-3.0-only
// These native readers consume fixed block layouts. A related GGUF model or
// filename is not a substitute for checking each tensor descriptor.
#pragma once
#include "core/ggml_types.hpp"
#include <cstdint>
namespace vegajet::q4 {
constexpr bool native_token_format(uint32_t t) { return GgmlType(t)==GgmlType::IQ4_NL || GgmlType(t)==GgmlType::BF16; }
constexpr bool native_ple_format(uint32_t t) { return GgmlType(t)==GgmlType::Q8_0 || GgmlType(t)==GgmlType::BF16; }
constexpr bool native_gate_up(uint32_t g, uint32_t u) { return g==u && (GgmlType(g)==GgmlType::Q4_K || GgmlType(g)==GgmlType::Q5_K); }
constexpr bool native_down(uint32_t d) { return GgmlType(d)==GgmlType::Q5_K || GgmlType(d)==GgmlType::Q6_K; }
// Host n-gram lookup indexes offset + (hash % vocab) in this mapped table.
constexpr bool native_ple_range(uint64_t table_rows, int64_t offset, int64_t vocab) {
    return table_rows && table_rows <= UINT32_MAX && offset >= 0 && vocab > 0 &&
           uint64_t(offset) <= table_rows && uint64_t(vocab) <= table_rows - uint64_t(offset);
}
}
