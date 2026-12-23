// SPDX-License-Identifier: AGPL-3.0-only
// Engine glue of the large-M prefill kernel suite (core/fast_prefill_suite.hpp).
//
// One lever, one path, and one rule: if the code object, the descriptor or the shape is not exactly what the kernel
// was gated on, the op keeps the path it has today. Nothing here is model specific.
//
//   VJ_FAST_PREFILL=1   prefill_chunk's dense GemvQ8Dp4a becomes vj_prefill_gemm_q8 (32-token tile at M <= 32, 64
//                       above), which reads one Q8_0 weight tile once and reuses it against the whole token tile.
//                       The descriptor is built from the op's own planes with the strides vj_vm_gemm_q8_kernel uses,
//                       so the block-32 integer dots and the per-block float combine are the same contraction in the
//                       same order.
//
// The batched BAR0 AllReduce is NOT wired here: VJ_BAR0_AR_BATCH belongs to the live prefill_chunk path, which keeps
// its M = 1 wire protocol, its uniform receive-bank pitch and its measured dispatch (RankState::batch_arb_va).
//
// DS4.1's Q8, Flash-MLA and grouped Q3/W4 MoE objects are resolved together and their descriptors are built by
// core/prefill_stage_host.hpp. The group MoE launches are dispatched by prefill_chunk_ds41 from its host CSR.
#include "core/vm_engine.hpp"

#include "core/fast_prefill_suite.hpp"
#include "core/prefill_stage_host.hpp"
#include "core/vm_lower_ds41.hpp"
#include "core/ds41_scratch_alias.hpp"
#include "ops/kernels/vj_prefill_moe_fitq_t3.hpp"
#include "ops/kernels/vj_prefill_moe_fitq_t3_v2.hpp"
#include "core/ds41_fitq_prefill_v2.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace vegajet::vmengine {

namespace {

namespace fs = vegajet::fpsuite;

// Descriptor staging for one chunk: 256 B slots, enough for every dense GEMM of a 42-layer chunk plus the CSR arrays
// of a routed-expert launch.  The scalar BATCH_TRUNK=0 raw split path also stages one embedded hc_pre / router table
// per token per layer (256 tokens * 40 layers * 2 tables * 256 B slots ~= 5.3 MiB), so keep headroom for that exact
// fallback without forcing it onto the descriptor-exhaustion error path.  Host side it is a vector; device side it is
// RankState::fast_desc_va.
constexpr size_t kLegacyStageBytes = 8u * 1024u * 1024u;
constexpr size_t kFastSlotAlign = 256u;

// Every kernel the large-M prefill objects export, in the order they are resolved. The old generic
// vj_vm_moe_iq_grouped* objects are not part of this tree or the DS4.1 prefill suite; DS4.1's Q3_DOT8
// routed + W4_DOT8 shared MoE phases are served by the eight vj_prefill_moe_q3_* exports below.
const char* const kFastSymbols[] = {
    // Dense Q8_0 x Q8_1 tiled GEMM: 32/64-row tiles, plain f32 and paired half-block activation scales.
    "vj_prefill_gemm_q8_32x64_kernel",
    "vj_prefill_gemm_q8_64x64_kernel",
    "vj_prefill_gemm_q8_32x64_h16_kernel",
    "vj_prefill_gemm_q8_64x64_h16_kernel",
    // DS4.1 sparse MLA flash prefill (absorbed 512 + 64 latent geometry).
    "vj_mla_flash_prefill",
    // DS41 large-M prefill suite (VJ_DS41_FAST_PREFILL=1): Q3_DOT8 routed + W4_DOT8 shared MoE.
    "vj_prefill_moe_q3_prep",
    "vj_prefill_moe_q3_gu4",
    "vj_prefill_moe_q3_gu8",
    "vj_prefill_moe_q3_dn4",
    "vj_prefill_moe_q3_dn8",
    "vj_prefill_moe_q3_dns4",
    "vj_prefill_moe_q3_dns8",
    "vj_prefill_moe_q3_combine",
    // Generic large-M prefill suite exports loaded alongside (FA2 / GDN sequence objects).
    "vj_prefill_fa2_quant_kernel",
    "vj_prefill_fa2_quant_f32q_kernel",
    "vj_prefill_seq_fa2",
    "vj_prefill_seq_gdn",
};

bool wants_prefill_suite() { return fs::fast_prefill() || vmplan::ds41_fast_prefill_on(); }

} // namespace

uint64_t VmEngine::fast_kernel(const RankState& s, const char* symbol) const {
    if (!symbol) return 0;
    for (const auto& k : s.fast_kernels)
        if (std::strcmp(k.symbol, symbol) == 0) return k.object;
    return 0;
}

bool VmEngine::fast_prefill_setup(RankState& s, uint32_t rank, std::string* why) {
    s.fast_kernels.clear();
    s.fast_desc_va = s.fast_desc_bytes = 0;
    if (!wants_prefill_suite()) return true;

    // 1. Resolve the kernel objects. A missing symbol disables the phase that needs it, never the engine.
    std::vector<std::string> missing;
    for (const char* sym : kFastSymbols) {
        uint64_t obj = 0;
        std::string kw;
        if (be_->kernel(rank, sym, &obj, &kw) && obj) {
            s.fast_kernels.push_back(RankState::FastKernel{sym, obj});
        } else {
            missing.push_back(sym);
        }
    }
    const char* fq = std::getenv("VJ_DS41_FITQ_FAST_PREFILL");
    const bool signed_wide = s.ds41_prefill && fq && !std::strcmp(fq, "1") &&
        std::any_of(plan_.launches.begin(), plan_.launches.end(),
                    [](const auto& l) { return l.attrs.count("fitq_signed"); });
    const char* fqv2 = std::getenv("VJ_DS41_FITQ_FAST_PREFILL_V2");
    const bool signed_wide_v2 = signed_wide && fqv2 && !std::strcmp(fqv2, "1");
    if (signed_wide) {
        if (signed_wide_v2) {
            for (const char* sym : fitq_prefill_v2::symbols) {
                uint64_t obj = 0;
                if (!be_->kernel(rank, sym, &obj, why) || !obj) {
                    if (why) *why = std::string("missing signed FITQ prefill v2 kernel: ") + sym;
                    return false;
                }
                s.fast_kernels.push_back(RankState::FastKernel{sym, obj});
            }
            if (fitq_prefill_v2::prefill_tile4_enabled()) {
                const char* sym = fitq_prefill_v2::tile4_symbol;
                uint64_t obj = 0;
                if (!be_->kernel(rank, sym, &obj, why) || !obj) {
                    if (why) *why = std::string("missing signed FITQ prefill v2 tile4 kernel: ") + sym;
                    return false;
                }
                s.fast_kernels.push_back(RankState::FastKernel{sym, obj});
            }
        } else {
            for (const char* sym : fitq_prefill::symbols) {
                uint64_t obj = 0;
                if (!be_->kernel(rank, sym, &obj, why) || !obj) {
                    if (why) *why = std::string("missing signed FITQ prefill kernel: ") + sym;
                    return false;
                }
                s.fast_kernels.push_back(RankState::FastKernel{sym, obj});
            }
        }
    }
    if (prefill_stage::turbo_moe()) {
        for (const char* sym : prefill_stage::kMoeTurboSymbols) {
            uint64_t obj = 0;
            std::string kw;
            if (be_->kernel(rank, sym, &obj, &kw) && obj)
                s.fast_kernels.push_back(RankState::FastKernel{sym, obj});
        }
    }
    for (const std::string& sym : missing) fs::note_symbol_missing(sym.c_str());
    if (s.fast_kernels.empty()) {
        std::fprintf(stderr, "[vegajet] fast prefill: rank %u: none of the suite's kernels is loaded; M = 1 paths kept\n",
                     rank);
        return true;
    }

    // 2. Descriptor staging. The descriptors are built on the host per chunk and uploaded once, so the arena only has
    // to hold one chunk's worth. VJ_DS41_SCRATCH_ALIAS=1: this prefill-only staging can share the decode value
    // arena (decode-only); the chunk wrapper re-seeds the value-arena constants after each chunk, and the descriptor
    // bytes are re-uploaded before every flush. When off the allocation is unchanged.
    kfd::KfdArena& arena = be_->arena(rank);
    // No router drains: retain every MoE/AR descriptor and even the split
    // fallback's per-token router tables (up to 512 aligned bytes per table).
    const size_t kFastStageBytes = prefill_stage::turbo_moe() ? 12u * 1024u * 1024u : kLegacyStageBytes;
    s.fast_desc_bytes = kFastStageBytes;
    const bool alias_values = s.scratch_alias && s.values && s.values_bytes >= kFastStageBytes &&
                              ds41_scratch_alias::phases_disjoint(ds41_scratch_alias::kDecode,
                                                                  ds41_scratch_alias::kPrefill) &&
                              (s.values & (kFastSlotAlign - 1u)) == 0;
    if (alias_values) {
        s.fast_desc_va = s.values;
        s.scratch_alias_saved_bytes += kFastStageBytes;
    } else {
        s.fast_desc_va = arena.alloc(s.fast_desc_bytes, kFastSlotAlign, kfd::Tier::HOT);
        if (!s.fast_desc_va) {
            if (signed_wide) {
                if (why) *why = "no room for signed FITQ prefill descriptors";
                return false;
            }
            std::fprintf(stderr, "[vegajet] fast prefill: rank %u: no room for %.0f KiB of descriptors; M = 1 paths kept\n",
                         rank, double(kFastStageBytes) / 1024.0);
            s.fast_desc_bytes = 0;
            s.fast_kernels.clear();
            return true;
        }
        const std::vector<uint8_t> zero(kFastStageBytes, 0);
        std::string uw;
        if (!be_->upload(rank, s.fast_desc_va, zero.data(), zero.size(), &uw)) {
            if (signed_wide) {
                if (why) *why = "signed FITQ prefill descriptor upload: " + uw;
                return false;
            }
            std::fprintf(stderr, "[vegajet] fast prefill: rank %u: descriptor arena upload failed (%s)\n", rank,
                         uw.c_str());
            s.fast_desc_va = s.fast_desc_bytes = 0;
            s.fast_kernels.clear();
            return true;
        }
    }

    std::fprintf(stderr, "[vegajet] fast prefill: rank %u: %zu of %zu kernels (%s%s%s), %.0f KiB of descriptors\n", rank,
                 s.fast_kernels.size(), s.fast_kernels.size() + missing.size(),
                 fs::fast_prefill() ? "VJ_FAST_PREFILL" : "", vmplan::ds41_fast_prefill_on() ? "VJ_DS41_FAST_PREFILL" : "",
                 fs::fast_prefill() || vmplan::ds41_fast_prefill_on() ? "" : "off",
                 double(s.fast_desc_bytes) / 1024.0);
    // VJ_DS41_FAST_PREFILL=1 additionally resolves the three DS41-1214 prefill objects (vj_prefill_gemm_q8,
    // vj_mla_flash_prefill, vj_prefill_moe_q3_grouped) and allocates the same per-chunk descriptor arena, so the
    // prefill_chunk dense-Q8 hook can dispatch vj_prefill_gemm_q8 through core/prefill_stage_host.hpp. The DS41
    // lowering marks eligible launches (fast_prefill_q8 / fast_prefill_mla / fast_prefill_moe_q3) for the flash-MLA
    // and grouped-Q3 MoE phases; their device-side router / selection producers keep the M = 1 standalone plan
    // authoritative when the lever is off (decode untouched), and the host launches for them are built by the same
    // ported header (make_flash_mla_launch / make_grouped_moe_launches) for an op-major prefill submit.
    (void)why;
    return true;
}

bool VmEngine::fast_push(RankState& s, std::vector<uint8_t>* stage, std::vector<BatchDispatch>* ds, const void* desc,
                         size_t desc_bytes, const fpsuite::Launch& l, bool barrier, std::string* why) const {
    if (!stage || !ds || !desc || !desc_bytes) return false;
    const uint64_t ko = fast_kernel(s, l.symbol);
    if (!ko) {
        fs::note_symbol_missing(l.symbol);
        return false;
    }
    const size_t off = (stage->size() + kFastSlotAlign - 1u) / kFastSlotAlign * kFastSlotAlign;
    if (off + desc_bytes > s.fast_desc_bytes) {
        if (why) *why = std::string("fast prefill: descriptor arena exhausted (") + l.symbol + ")";
        return false;
    }
    stage->resize(off + desc_bytes, 0);
    std::memcpy(stage->data() + off, desc, desc_bytes);
    BatchDispatch fd{};
    fd.barrier = barrier;
    fd.kernel_object = ko;
    fd.wg_x = l.wg_x;
    fd.wg_y = l.wg_y;
    fd.wg_z = l.wg_z;
    fd.grid_x = l.grid_x(); // workitems: never workgroups
    fd.grid_y = l.wgs_y;
    fd.grid_z = l.wgs_z;
    std::memcpy(fd.kernarg, &l.args, fs::kKernargBytes);
    fd.kernarg_bytes = fs::kKernargBytes; // == hidden_block_count_x offset, 24
    ds->push_back(fd);
    return true;
}

} // namespace vegajet::vmengine
