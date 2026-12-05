// SPDX-License-Identifier: AGPL-3.0-only
// PagedKvStore slot arithmetic, shared by the VM kernels (ops/kernels/vj_universal_vm.hip kv_store) and their CPU
// tests. The cache is FP16 [physical_page][page_tokens][plane width]; logical page position / page_tokens maps to a
// physical page through page_table. GQA: both planes are heads x dim wide. MLA (v_dim != 0): two planes of unequal
// width -- k = the latent (heads 1 x kv_lora), v = the rotary key (heads 1 x qk_rope) -- each laid out by its own
// width, so neither plane overflows into the next token's row.
#pragma once

#include "ops/kernels/vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_math.hpp"

namespace vegajet::vmmath {

struct KvSlots {
    uint64_t k_base, v_base;  // FP16 element offsets of this token's row in each plane
    uint64_t k_width, v_width;
};

// false: the position falls outside the mapped pages (the kernel sets status bit 0).
VJ_HD bool kv_slots(const vegajet::vm::KvStoreDesc& s, uint32_t physical_page, KvSlots* out) {
    if (!s.page_tokens || physical_page >= s.pages) return false;
    out->k_width = uint64_t(s.heads) * s.dim;
    out->v_width = uint64_t(s.heads) * (s.v_dim ? s.v_dim : s.dim);
    const uint64_t row = uint64_t(physical_page) * s.page_tokens + s.position % s.page_tokens;
    out->k_base = row * out->k_width;
    out->v_base = row * out->v_width;
    return true;
}

}  // namespace vegajet::vmmath
