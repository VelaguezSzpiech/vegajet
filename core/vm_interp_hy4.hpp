// SPDX-License-Identifier: AGPL-3.0-only
// CPU interpreter for the hy_v4_flash (Hy4-flash) VM opcodes: the host twin of the vj_vm_mla_block / vj_vm_index_block
// / Engram paths of ops/kernels/vj_universal_vm.hip, with the descriptor ABI of ops/kernels/vj_vm_desc.hpp and the
// shared scalar math of ops/kernels/vj_vm_math.hpp. Same contract as run_op_qwen4exp (core/vm_interp_qwen4exp.hpp):
//
//   *handled = true for exactly these opcodes, false (and return true) for every other one:
//     MlaAbsorb, LatentAttention, IndexerScore, IndexerTopK, KPool, KPoolGate, EngramRows, EngramGate, EngramDelta
//   returns false with a reason in *why on an invalid descriptor (zero / overflowing dimensions, a null pointer the
//   op needs); never reads or writes outside the extents the descriptor names (Memory::ptr bounds-checks them).
//
// Semantics (authoritative text: the comment block above each opcode in ops/kernels/vj_vm_desc.hpp; the device code in
// ops/kernels/vj_universal_vm.hip is the tie-breaker):
//   MlaAbsorb       q [H, stride] x wk_b [H, kv_lora, nope] (FP32, or FP16 with vm::F16Weights) -> out [H, kv_lora].
//   LatentAttention LatentDesc: per head, softmax(scale * (q_lat . latent[t] + q_rot . rot_key[t])) over t < tokens,
//                   honouring the optional ptr1 AttnMaskDesc (sliding window, sinks, indexer block selection), then
//                   value_proj of the weighted latent -> out [H, output_dim].
//   IndexerScore    scores[b] = scale * sum_h w_h relu(q_h . keys[b]) (w == 0 -> 1) for b < blocks.
//   IndexerTopK     sel bit b = 1 for the `keep` best complete blocks (score desc, index asc) plus the tail.
//   KPool           keys[block] = mean of `ratio` raw keys from token block * ratio, then the RMS norm / RoPE the
//                   descriptor names.
//   KPoolGate       softmax(gate + ape) . value pooling over packed [value | gate] raw rows.
//   EngramRows / EngramGate / EngramDelta   EngramDesc, as documented in vj_vm_desc.hpp.
// Accumulation order follows the device code where it is fixed (serial per lane); results are compared against the
// device with a tolerance, not bit for bit.
#pragma once
#include "core/vm_interp.hpp"

namespace vegajet::vminterp {
bool run_op_hy4(Memory& mem, const vm::VjVmOpDesc& op, std::string* why, bool* handled);
}
