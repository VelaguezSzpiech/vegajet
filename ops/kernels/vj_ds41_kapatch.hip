// SPDX-License-Identifier: AGPL-3.0-only
// vj_ds41_kapatch.hip -- proposal diagnostic and optional verify packet stores (gfx906).
//
// Reads the GPU-resident DSpark 5-slot packed readback buffer:
//   packed[0]                  = did0 (anchor)
//   packed[1 .. slots]         = draft_id[0 .. slots-1]
//   packed[1+slots .. 2*slots] = confidence_logit[0 .. slots-1] (IEEE-754 float bits)
//
// Evaluates anchor check, vocabulary bounds, and optional confidence/survival gate entirely in GPU
// registers (single Wave64 lane 0; zero LDS, zero spills, zero flat ops, zero untracked asm loads).
// On exact width match (`1 + kept == baked_verify_m`), patches the subsequent prebaked verify AQL
// packet's kernarg/grid fields directly in VRAM, executes `s_waitcnt vmcnt(0)` + AGENT release fence,
// and optionally publishes the verify packet header last.
//
// A separate retirement packet turns a rejected, still-invalid slot into a dispatchable noop.
#if defined(__HIP__) || defined(__HIPCC__) || !defined(VJ_KAPATCH_CPU_TEST)
#include <hip/hip_runtime.h>
#endif
#include <cstdint>
#include "vj_ds41_kapatch_abi.hpp"

namespace {

using GP_U32  = uint32_t __attribute__((address_space(1)))*;
using GPC_U32 = const uint32_t __attribute__((address_space(1)))*;
using GP_U16  = uint16_t __attribute__((address_space(1)))*;
using GP_U64  = uint64_t __attribute__((address_space(1)))*;

using vegajet::kapatch::KapatchArgs;
using vegajet::kapatch::KapatchStatus;

__device__ __forceinline__ void terminal_drain() {
#if defined(__HIP__) || defined(__HIPCC__) || !defined(VJ_KAPATCH_CPU_TEST)
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#endif
}

__device__ __forceinline__ void agent_release_drain() {
    // gfx906 has a unified vmcnt counter (no separate vscnt): vmcnt(0) drains every prior global store.
#if defined(__HIP__) || defined(__HIPCC__) || !defined(VJ_KAPATCH_CPU_TEST)
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __threadfence_system(); // CP ring and kernarg pool may be GTT
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#endif
}

__device__ __forceinline__ void write_status(uint64_t status_va,
                                             uint32_t status,
                                             uint32_t epoch,
                                             uint32_t did0,
                                             uint32_t kept,
                                             uint32_t verify_m,
                                             uint32_t patched_grid_x,
                                             uint32_t patched_mask,
                                             uint32_t bad_slot) {
    if (!vegajet::kapatch::valid_status_va(status_va)) {
        agent_release_drain();
        return;
    }
    GP_U32 st = reinterpret_cast<GP_U32>(status_va);
    st[0] = status;
    st[1] = epoch;
    st[2] = did0;
    st[3] = kept;
    st[4] = verify_m;
    st[5] = patched_grid_x;
    st[6] = patched_mask;
    st[7] = bad_slot;
    agent_release_drain();
}

}  // namespace

extern "C" __global__ __launch_bounds__(64, 6)
void vj_ds41_kapatch(KapatchArgs a) {
    using namespace vegajet::kapatch;

    do {
    if (blockIdx.x != 0u || threadIdx.x != 0u) break;

    // 1. Malformed bindings authorize NO stores, including error status and noop KD.
    // Host preflight reports BadParam; a missing fresh completion is never a hit.
    if (!is_valid_kapatch_params(a)) break;

    // 2. Read DSpark 5-slot packed buffer via address_space(1) global loads (tracked by LLVM SIInsertWaitcnts).
    GPC_U32 packed = reinterpret_cast<GPC_U32>(a.readback_va);
    const uint32_t did0 = packed[0];
    const uint32_t slots = a.slots;

    uint32_t draft_ids[kMaxDraftSlots] = {};
    float    conf_logits[kMaxDraftSlots] = {};
    for (uint32_t j = 0u; j < kMaxDraftSlots; ++j) {
        if (j < slots) {
            draft_ids[j] = packed[1u + j];
            if (a.flags & kFlagUseConfGate) {
                const uint32_t bits = packed[1u + slots + j];
                conf_logits[j] = __uint_as_float(bits);
            }
        }
    }

    // 3. Anchor invariant check.
    if ((a.flags & kFlagCheckAnchor) && did0 != a.expected_anchor) {
        uint32_t mask = 0u;
        if (a.flags & kFlagMismatchNoopKd) {
            GP_U64 pkt_kd = reinterpret_cast<GP_U64>(a.verify_pkt_va + kAqlOffKernelObject);
            pkt_kd[0] = a.noop_kernel_object;
            mask |= kPatchedMismatchNoop;
        }
        agent_release_drain();
        write_status(a.status_va, kStatusAnchorMismatch, a.epoch, did0, 0u, 0u, 0u, mask, 0u);
        break;
    }

    // 4. Token-ID validity + optional confidence/survival gate.
    const bool use_conf = (a.flags & kFlagUseConfGate) != 0u;
    uint32_t kept = 0u;
    uint32_t bad_slot = 0xFFFFFFFFu;
    uint32_t invalid_tok = 0u;
    double survival = 1.0;

    for (uint32_t j = 0u; j < kMaxDraftSlots; ++j) {
        if (j >= a.k_max) break;
        const uint32_t tid = draft_ids[j];
        if (a.vocab_size != 0u && tid >= a.vocab_size) {
            bad_slot = j;
            invalid_tok = 1u;
            break;
        }
        if (use_conf) {
            const float p = confidence_probability(conf_logits[j]);
            survival *= p;
            if (j >= a.k_min && (p < a.p_min || survival < a.surv_min)) {
                bad_slot = j;
                break;
            }
        }
        ++kept;
    }

    // If an invalid token appeared before reaching k_min, fail closed to host fallback.
    if (invalid_tok && (kept < a.k_min || a.flags == kChainFlags)) {
        uint32_t mask = 0u;
        if (a.flags & kFlagMismatchNoopKd) {
            GP_U64 pkt_kd = reinterpret_cast<GP_U64>(a.verify_pkt_va + kAqlOffKernelObject);
            pkt_kd[0] = a.noop_kernel_object;
            mask |= kPatchedMismatchNoop;
        }
        agent_release_drain();
        write_status(a.status_va, kStatusInvalidToken, a.epoch, did0, kept, 1u + kept, 0u, mask, bad_slot);
        break;
    }

    const uint32_t verify_m = 1u + kept;

    // 5. Exact matching-width check: only zero-host patch when 1 + kept == baked_verify_m.
    if (!tokens_only(a) && verify_m != a.baked_verify_m) {
        uint32_t mask = 0u;
        if (a.flags & kFlagMismatchNoopKd) {
            GP_U64 pkt_kd = reinterpret_cast<GP_U64>(a.verify_pkt_va + kAqlOffKernelObject);
            pkt_kd[0] = a.noop_kernel_object;
            mask |= kPatchedMismatchNoop;
        }
        agent_release_drain();
        write_status(a.status_va, invalid_tok ? kStatusInvalidToken : kStatusWidthMismatch,
                     a.epoch, did0, kept, verify_m, 0u, mask, bad_slot);
        break;
    }

    // 6. Patch token buffer + verify kernarg slot + verify AQL packet fields in VRAM.
    uint32_t mask = 0u;
    if (a.flags & kFlagWriteTokBuf) {
        GP_U32 tok = reinterpret_cast<GP_U32>(a.tok_buf_va);
        tok[0] = did0;
        for (uint32_t j = 0u; j < kMaxDraftSlots; ++j) {
            if (j < kept) tok[1u + j] = draft_ids[j];
        }
        mask |= kPatchedTokBuf;
    }
    if (a.flags & kFlagPatchKernargM) {
        GP_U32 ka_m = reinterpret_cast<GP_U32>(a.verify_kernarg_va + a.ka_m_off);
        ka_m[0] = verify_m;
        mask |= kPatchedKernargM;
    }
    if (a.flags & kFlagPatchKernargTokPtr) {
        GP_U64 ka_tok = reinterpret_cast<GP_U64>(a.verify_kernarg_va + a.ka_tok_ptr_off);
        ka_tok[0] = a.tok_buf_va;
        mask |= kPatchedKernargTokPtr;
    }
    if (a.flags & kFlagPatchPktGridX) {
        GP_U32 pkt_gx = reinterpret_cast<GP_U32>(a.verify_pkt_va + kAqlOffGridSizeX);
        pkt_gx[0] = a.patched_grid_x;
        mask |= kPatchedPktGridX;
    }
    if (a.flags & kFlagPatchPktKernargVa) {
        GP_U64 pkt_ka = reinterpret_cast<GP_U64>(a.verify_pkt_va + kAqlOffKernargAddress);
        pkt_ka[0] = a.verify_kernarg_va;
        mask |= kPatchedPktKernargVa;
    }

    // Drain every payload/kernarg/packet store and publish AGENT release BEFORE header or status.
    agent_release_drain();

    // Publish AQL dispatch header LAST so the CP never observes a valid header before patched payload.
    if (a.flags & kFlagPatchPktHeader) {
        GP_U16 pkt_hdr = reinterpret_cast<GP_U16>(a.verify_pkt_va + kAqlOffHeader);
        pkt_hdr[0] = a.valid_header;
        mask |= kPatchedPktHeader;
        agent_release_drain();
    }

    write_status(a.status_va, tokens_only(a) ? kStatusTokensOnly : kStatusPatched, a.epoch, did0, kept, verify_m,
                 (a.flags & kFlagPatchPktGridX) ? a.patched_grid_x : 0u, mask, bad_slot);
    // Final drain before s_endpgm so status is visible to the subsequent acquire fence / host readback.
    agent_release_drain();
    } while (false);
    terminal_drain();
}

// A KD substitution alone cannot retire an INVALID AQL slot. This barrier dispatch
// follows the gate, never touches successful packets, and publishes ONLY the noop.
extern "C" __global__ __launch_bounds__(64)
void vj_ds41_kapatch_retire(KapatchArgs a) {
    using namespace vegajet::kapatch;
    if (threadIdx.x || blockIdx.x || a.flags != kChainFlags || !a.status_va ||
        !is_valid_kapatch_params(a)) return;
    GPC_U32 st = reinterpret_cast<GPC_U32>(a.status_va);
    if (st[1] != a.epoch || st[6] != kPatchedMismatchNoop) return;
    if (*reinterpret_cast<GP_U64>(a.verify_pkt_va + kAqlOffKernelObject) != a.noop_kernel_object) return;
    agent_release_drain();
    *reinterpret_cast<GP_U16>(a.verify_pkt_va) = a.valid_header;
    agent_release_drain();
}

extern "C" __global__ __launch_bounds__(256)
void vj_ds41_kapatch_noop(vegajet::kapatch::VerifySeed) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t v = threadIdx.x;
    asm volatile("" : "+v"(v));
#endif
}

// First verify dispatch: gather BF16 embeddings directly from the immutable
// USERPTR image, widening into the same row images as vj_ds41_verify_seed_bf16.
extern "C" __global__ __launch_bounds__(256)
void vj_ds41_kapatch_verify(vegajet::kapatch::VerifySeed a) {
    using namespace vegajet::kapatch;
    const uint32_t m = blockIdx.y, c = blockIdx.x * 256u + threadIdx.x;
    if (!a.tokens || a.M != a.baked_m || m >= a.M || c >= a.cols) return;
    GP_U32 st = reinterpret_cast<GP_U32>(a.status);
    if (st[1] != a.epoch || st[4] != a.M || st[6] != kChainMask) return;
    const uint32_t token = reinterpret_cast<GPC_U32>(a.tokens)[m];
    if (token >= a.vocab) return;
    const uint32_t bits = uint32_t(reinterpret_cast<GP_U16>(a.table)[uint64_t(token) * a.cols + c]) << 16;
    const uint32_t i = m * a.cols + c;
    if (a.x) reinterpret_cast<GP_U32>(a.x)[i] = bits;
    if (a.res) reinterpret_cast<GP_U32>(a.res)[i] = 0;
    if (a.hc) for (uint32_t h = 0; h < a.streams; ++h)
        reinterpret_cast<GP_U32>(a.hc)[(m * a.streams + h) * a.cols + c] = bits;
    if (a.premix && c < 4) reinterpret_cast<GP_U32>(a.premix)[m * 4 + c] = c ? 0u : 0x3f800000u;
    if (!m && !c) st[0] = kStatusConsumed; // host also waits for the trailing SYSTEM barrier
    terminal_drain();
}
