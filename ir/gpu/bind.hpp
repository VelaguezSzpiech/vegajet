// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/cpu.hpp"
#include "universal_draft/core/emit_bytecode.hpp"

namespace universal::gpu {
// Explicit physical override for a logical F32 Linear weight. Q8 uses signed
// bytes; Q4 uses signed low-nibble-first pairs, scales are FP16 per row/32.
// This also opts that Linear into dynamic Q8 activation quantization. prepare()
// verifies the supplied logical weight equals this payload's dequantization.
struct PackedMatrix {
    uint32_t opcode = vegajet::vm::GemvQ8Dp4a;
    std::vector<uint8_t> data;
    std::vector<uint16_t> scales;
};
struct BindOptions {
    std::map<ValueId,PackedMatrix> packed_weights;
    // The existing flash VM consumes FP16 KV, not schema-2 F32. Never implicit.
    bool allow_f16_kv = false;
    uint64_t max_arena_bytes = UINT64_MAX;
};
struct Allocation {
    uint64_t offset = 0, bytes = 0, reserved = 0;
    size_t first = 0, last = 0; // inclusive node boundaries; dispatches complete synchronously
    ValueId root = 0;          // View aliases share the root's entire lifetime
};
struct Relocation { uint64_t field, target; };
struct Constant { uint64_t offset; std::vector<uint8_t> bytes; };
struct PositionPatch { size_t descriptor; ValueId input; size_t token; };
struct Program {
    Graph graph;
    std::vector<Allocation> values;
    std::vector<vegajet::vm::VjVmOpDesc> ops; // pointers are arena-relative offsets
    std::vector<NodeId> origins;
    std::vector<DeviceSegment> segments;
    std::vector<Constant> constants;
    std::vector<Relocation> relocations; // includes nested descriptors, never host addresses
    std::vector<PositionPatch> positions;
    std::map<ValueId,PackedMatrix> packed_weights;
    uint64_t arena_bytes = 0, descriptors_offset = 0, status_offset = 0;
};
// No disk-layout guesses: schema 2 exposes only F32/U32/Effect, not packed weights.
// Unknown opcodes, effects, quantization and nonrepresentable attributes fail closed.
Program bind(const Graph&, BindOptions = {});
void validate_plan(const Program&);
// Validates all external tensors, bakes external token gathers and RoPE positions,
// writes constants/descriptors, then relocates every pointer to arena_base.
// Embed outputs are pinned for the invocation; View is a checked zero-copy alias.
std::vector<uint8_t> prepare(const Program&, const CpuBindings&, uint64_t arena_base);
void relocate(const Program&, std::vector<uint8_t>& image, uint64_t arena_base);
CpuTensor read_value(const Program&, const std::vector<uint8_t>& image, ValueId);
// Memory-plan oracle: executes each node with ir/cpu.cpp semantics, reading and
// writing only its planned ranges (not an unbounded map of retained SSA tensors).
CpuBindings emulate_semantics(const Program&, const CpuBindings&);
} // namespace universal::gpu
