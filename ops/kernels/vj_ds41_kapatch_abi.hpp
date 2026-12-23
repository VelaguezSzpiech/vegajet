// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_GPU_KAPATCH=1: chained DSpark -> BF16 verify seed (default OFF).
//
// Reads the GPU-resident DSpark 5-slot packed readback buffer:
//   packed[0]                      = did0 (anchor token ID)
//   packed[1 .. slots]             = draft_id[0 .. slots-1]
//   packed[1+slots .. 2*slots]     = confidence_logit[0 .. slots-1] (IEEE-754 float bits)
//
// Evaluates anchor, vocabulary bounds, and optional confidence/survival gates on-GPU,
// then on exact width match (`1 + kept == baked_verify_m`) patches the subsequent prebaked
// verify AQL dispatch packet's kernarg/grid fields (and optional token-ID buffer + header)
// with a release before CP publication.
//
// Host/device layout invariants: every field is naturally aligned; no hidden padding.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace vegajet::kapatch {

constexpr const char* kEnvVar = "VJ_DS41_GPU_KAPATCH";
constexpr uint32_t kMaxDraftSlots = 5u;
constexpr uint32_t kMaxVerifyM = 1u + kMaxDraftSlots;  // 6 (root + 5 DSpark drafts)
constexpr uint32_t kInvalidOffset = 0xFFFFFFFFu;

// AQL Dispatch Packet byte offsets (matches vegajet::kfd::AqlDispatchPacket, core/kfd_device.hpp).
constexpr uint32_t kAqlOffHeader = 0x00u;           // uint16_t
constexpr uint32_t kAqlOffWorkgroupX = 0x04u;       // uint16_t
constexpr uint32_t kAqlOffGridSizeX = 0x0Cu;        // uint32_t
constexpr uint32_t kAqlOffKernelObject = 0x20u;     // uint64_t
constexpr uint32_t kAqlOffKernargAddress = 0x28u;   // uint64_t
constexpr uint32_t kAqlPacketBytes = 64u;

// Status codes written into KapatchStatus::status.
enum Status : uint32_t {
    kStatusConsumed       = 7u,  // verify seed acknowledged; still require queue completion
    kStatusIdle           = 0u,
    kStatusPatched        = 1u,  // exact width match: verify packet/kernarg patched in VRAM
    kStatusWidthMismatch  = 2u,  // 1 + kept != baked_verify_m: host fallback required
    kStatusAnchorMismatch = 3u,  // packed[0] != expected_anchor
    kStatusInvalidToken   = 4u,  // draft_id[j] >= vocab_size (stopped/rejected)
    kStatusBadParam       = 5u,  // malformed KapatchArgs (null pointer, bad offset/grid)
    kStatusTokensOnly     = 6u,  // no verify stores, no verify template implied
};

// Bitmask for KapatchArgs::flags.
enum Flags : uint32_t {
    kFlagWriteTokBuf        = 1u << 0,  // write [did0, draft_id[0..kept-1]] to tok_buf_va
    kFlagPatchKernargM      = 1u << 1,  // write verify_M (u32) to verify_kernarg_va + ka_m_off
    kFlagPatchKernargTokPtr = 1u << 2,  // write tok_buf_va (u64) to verify_kernarg_va + ka_tok_ptr_off
    kFlagPatchPktGridX      = 1u << 3,  // write patched_grid_x (u32) to verify_pkt_va + 0x0C
    kFlagPatchPktKernargVa  = 1u << 4,  // write verify_kernarg_va (u64) to verify_pkt_va + 0x28
    kFlagPatchPktHeader     = 1u << 5,  // publish valid_header (u16) to verify_pkt_va + 0x00 LAST
    kFlagMismatchNoopKd     = 1u << 6,  // on mismatch/error, write noop_kernel_object to verify_pkt_va + 0x20
    kFlagCheckAnchor        = 1u << 7,  // require packed[0] == expected_anchor
    kFlagUseConfGate        = 1u << 8,  // gate draft slots with per-slot p_min & cumulative surv_min
    kFlagPatchKernargPos    = 1u << 9,  // (reserved for future pos patching)
};

// Bitmask recording which fields were actually written (KapatchStatus::patched_mask).
enum PatchedBits : uint32_t {
    kPatchedTokBuf        = 1u << 0,
    kPatchedKernargM      = 1u << 1,
    kPatchedKernargTokPtr = 1u << 2,
    kPatchedPktGridX      = 1u << 3,
    kPatchedPktKernargVa  = 1u << 4,
    kPatchedPktHeader     = 1u << 5,
    kPatchedMismatchNoop  = 1u << 6,
};

constexpr uint32_t kChainFlags = kFlagCheckAnchor | kFlagUseConfGate | kFlagWriteTokBuf |
    kFlagPatchKernargM | kFlagPatchKernargTokPtr | kFlagPatchPktHeader | kFlagMismatchNoopKd;
constexpr uint32_t kChainMask = kPatchedTokBuf | kPatchedKernargM | kPatchedKernargTokPtr | kPatchedPktHeader;

// Token-indexed equivalent of vj_ds41_verify_seed_bf16. Only M/tokens are mutable.
struct alignas(8) VerifySeed {
    uint64_t tokens, table, status, x, res, hc, premix;
    uint32_t M, epoch, cols, streams, vocab, baked_m;
};
static_assert(sizeof(VerifySeed) == 80);
constexpr uint32_t verify_m_offset = offsetof(VerifySeed, M);
constexpr uint32_t verify_tok_ptr_offset = offsetof(VerifySeed, tokens);

struct alignas(8) KapatchArgs {
    uint64_t readback_va;         // +0x00: packed [did0, ids[slots], conf_logits[slots]]
    uint64_t verify_pkt_va;       // +0x08: target AqlDispatchPacket VA in ring (64 B aligned)
    uint64_t verify_kernarg_va;   // +0x10: target verify kernarg slot VA (8 B aligned)
    uint64_t tok_buf_va;          // +0x18: optional uint32[1 + slots] destination token buffer
    uint64_t status_va;           // +0x20: optional KapatchStatus output VA (32 B, 8 B aligned)
    uint64_t noop_kernel_object;  // +0x28: optional NOP kernel descriptor VA for kFlagMismatchNoopKd
    uint32_t expected_anchor;     // +0x30: expected did0 when kFlagCheckAnchor is set
    uint32_t vocab_size;          // +0x34: valid token ID upper bound (exclusive)
    uint32_t slots;               // +0x38: DSpark draft slot count (1..kMaxDraftSlots)
    uint32_t k_min;               // +0x3C: minimum kept drafts (0..slots)
    uint32_t k_max;               // +0x40: maximum kept drafts (k_min..slots)
    uint32_t baked_verify_m;      // +0x44: prebaked verify packet width M (1..1+slots)
    uint32_t patched_grid_x;      // +0x48: work-item grid_size_x written on exact match
    uint32_t wg_x;                // +0x4C: verify workgroup_size_x (patched_grid_x % wg_x == 0)
    uint32_t ka_m_off;            // +0x50: verify kernarg offset for u32 verify_M (4 B aligned)
    uint32_t ka_tok_ptr_off;      // +0x54: verify kernarg offset for u64 tok_buf_va (8 B aligned)
    double   p_min;               // +0x58: per-slot minimum sigmoid(logit) (0..1)
    double   surv_min;            // +0x60: cumulative survival floor (0..1)
    uint32_t flags;               // +0x68: Flags bitmask
    uint16_t valid_header;        // +0x6C: AQL dispatch header published LAST on exact match
    uint16_t reserved0;           // +0x6E: 0
    uint32_t epoch;               // +0x70: monotonic step epoch echoed into KapatchStatus
    uint32_t verify_kernarg_bytes; // +0x74: bound typed extent, not the queue slot stride
};
static_assert(sizeof(KapatchArgs) == 120, "KapatchArgs must be 120 bytes");
static_assert(offsetof(KapatchArgs, readback_va) == 0x00, "offset mismatch");
static_assert(offsetof(KapatchArgs, verify_pkt_va) == 0x08, "offset mismatch");
static_assert(offsetof(KapatchArgs, verify_kernarg_va) == 0x10, "offset mismatch");
static_assert(offsetof(KapatchArgs, tok_buf_va) == 0x18, "offset mismatch");
static_assert(offsetof(KapatchArgs, status_va) == 0x20, "offset mismatch");
static_assert(offsetof(KapatchArgs, noop_kernel_object) == 0x28, "offset mismatch");
static_assert(offsetof(KapatchArgs, expected_anchor) == 0x30, "offset mismatch");
static_assert(offsetof(KapatchArgs, surv_min) == 0x60, "offset mismatch");
static_assert(offsetof(KapatchArgs, flags) == 0x68, "offset mismatch");
static_assert(offsetof(KapatchArgs, valid_header) == 0x6C, "offset mismatch");
static_assert(offsetof(KapatchArgs, epoch) == 0x70, "offset mismatch");

struct alignas(8) KapatchStatus {
    uint32_t status;         // +0x00: Status enum
    uint32_t epoch;          // +0x04: echoed KapatchArgs::epoch
    uint32_t did0;           // +0x08: anchor read from packed[0]
    uint32_t kept;           // +0x0C: draft tokens kept by gate (0..slots)
    uint32_t verify_m;       // +0x10: 1 + kept
    uint32_t patched_grid_x; // +0x14: grid_size_x written (0 if not patched)
    uint32_t patched_mask;   // +0x18: PatchedBits bitmask
    uint32_t bad_slot;       // +0x1C: index of first invalid/rejected slot (0xFFFFFFFF if none)
};
static_assert(sizeof(KapatchStatus) == 32, "KapatchStatus must be 32 bytes");

inline bool env_enabled() {
    static const bool on = [] {
        const char* e = std::getenv(kEnvVar);
        return e && std::strcmp(e, "1") == 0;
    }();
    return on;
}

#if defined(__HIPCC__) || defined(__HIP__)
#define VJ_KP_HD __host__ __device__ __forceinline__
#else
#define VJ_KP_HD inline
#endif

// Match dspark_confidence_keep_logits: stable double sigmoid, then round
// each probability to float before accumulating the product in double.
VJ_KP_HD float confidence_probability(float logit) {
    if (!std::isfinite(logit)) return 0.0f;
    const double x = logit;
    const double e = std::exp(x >= 0.0 ? -x : x);
    return static_cast<float>((x >= 0.0 ? 1.0 : e) / (1.0 + e));
}

// A cascade may append up to neural_room after confidence truncation.
// Independent cascade splice can use a still larger verify budget.
inline bool cascade_width_stable(bool enabled, bool splice, uint32_t k, uint32_t neural_room,
                                 double threshold, uint32_t min_keep) {
    return !enabled || (!splice && k >= neural_room && (!(threshold > 0) || min_keep >= neural_room));
}

VJ_KP_HD bool tokens_only(const KapatchArgs& a) {
    return a.flags == (kFlagWriteTokBuf | kFlagCheckAnchor);
}

VJ_KP_HD bool valid_status_va(uint64_t va) {
    return va && !(va & 7ull) && va <= UINT64_MAX - (sizeof(KapatchStatus) - 1);
}

inline bool diagnostic_shape(uint32_t slots, uint32_t k, uint64_t vocab) {
    return slots == kMaxDraftSlots && k && k <= slots && vocab && vocab <= UINT32_MAX;
}

inline bool diagnostic_complete(const KapatchArgs& a, const KapatchStatus& s) {
    return tokens_only(a) && s.status == kStatusTokensOnly && s.epoch == a.epoch &&
        s.patched_mask == kPatchedTokBuf && s.did0 == a.expected_anchor && s.kept == a.k_max &&
        s.verify_m == 1u + s.kept && !s.patched_grid_x && s.bad_slot == UINT32_MAX;
}

// Check entire bindings, not just the fields selected by this launch. In particular
// the error path must never write status into an unpublished packet or its payload.
// Zero VA denotes an absent optional binding. Compare by distance to avoid end wrap.
VJ_KP_HD bool disjoint(uint64_t a, uint64_t na, uint64_t b, uint64_t nb) {
    return !a || !b || (a < b ? b - a >= na : a - b >= nb);
}

VJ_KP_HD bool separate_buffers(const KapatchArgs& a) {
    const uint64_t s = a.status_va, p = a.verify_pkt_va, k = a.verify_kernarg_va;
    const uint64_t t = a.tok_buf_va, r = a.readback_va, d = a.noop_kernel_object;
    constexpr uint32_t ns = sizeof(KapatchStatus), np = kAqlPacketBytes, nd = 64;
    const uint32_t nk = a.verify_kernarg_bytes;
    const uint32_t nt = (1u + a.slots) * sizeof(uint32_t);
    const uint32_t nr = (1u + 2u * a.slots) * sizeof(uint32_t);
    return disjoint(s, ns, p, np) && disjoint(s, ns, k, nk) && disjoint(s, ns, t, nt) &&
           disjoint(p, np, k, nk) && disjoint(p, np, t, nt) && disjoint(k, nk, t, nt) &&
           disjoint(s, ns, r, nr) && disjoint(p, np, r, nr) && disjoint(k, nk, r, nr) &&
           disjoint(t, nt, r, nr) && disjoint(s, ns, d, nd) && disjoint(p, np, d, nd) &&
           disjoint(k, nk, d, nd) && disjoint(t, nt, d, nd);
}

VJ_KP_HD bool is_valid_kapatch_params(const KapatchArgs& a) {
    if (a.reserved0 || (a.flags & ~0x1ffu)) return false;
    if (a.readback_va > UINT64_MAX - 43u || a.verify_pkt_va > UINT64_MAX - 63u ||
        a.tok_buf_va > UINT64_MAX - 23u) return false;
    if (a.readback_va == 0ull || (a.readback_va & 3ull) != 0ull) return false;
    if (a.slots == 0u || a.slots > kMaxDraftSlots) return false;
    if (a.k_min > a.k_max || a.k_max > a.slots) return false;
    if (tokens_only(a)) {
        if (!a.status_va || !a.epoch || a.verify_pkt_va || a.verify_kernarg_va || a.noop_kernel_object ||
            a.patched_grid_x || a.wg_x || a.valid_header || a.ka_m_off || a.ka_tok_ptr_off || a.p_min || a.surv_min ||
            a.baked_verify_m || !a.vocab_size || a.expected_anchor >= a.vocab_size ||
            !a.k_max || a.k_min != a.k_max) return false;
    } else if (!(a.flags & (kFlagPatchKernargM | kFlagPatchKernargTokPtr | kFlagPatchPktGridX |
                            kFlagPatchPktKernargVa | kFlagPatchPktHeader)) ||
               !a.baked_verify_m || a.baked_verify_m > 1u + a.slots) return false;
    if ((a.flags & kFlagUseConfGate) && !(a.p_min >= 0 && a.p_min <= 1 && a.surv_min >= 0 && a.surv_min <= 1))
        return false;
    if ((a.flags & (kFlagWriteTokBuf | kFlagPatchKernargTokPtr)) && (!a.tok_buf_va || (a.tok_buf_va & 3ull))) return false;
    if ((a.flags & (kFlagPatchKernargM | kFlagPatchKernargTokPtr)) &&
        (a.verify_kernarg_va == 0ull || (a.verify_kernarg_va & 7ull) != 0ull)) return false;
    const uint32_t extent = a.verify_kernarg_bytes;
    if (!!extent != !!a.verify_kernarg_va || extent > 768u || a.verify_kernarg_va > UINT64_MAX - extent) return false;
    const bool m = a.flags & kFlagPatchKernargM;
    const bool ptr = a.flags & kFlagPatchKernargTokPtr;
    if (m && (extent < 4 || (a.ka_m_off & 3u) || a.ka_m_off > extent - 4)) return false;
    if (ptr && (extent < 8 || (a.ka_tok_ptr_off & 7u) || a.ka_tok_ptr_off > extent - 8)) return false;
    if (m && ptr && a.ka_m_off < a.ka_tok_ptr_off + 8 && a.ka_tok_ptr_off < a.ka_m_off + 4) return false;
    // Kernel dispatch, barrier, acquire/release both AGENT or both SYSTEM.
    if ((a.flags & kFlagPatchPktHeader) && a.valid_header != 0x0b02u && a.valid_header != 0x1502u) return false;
    if ((a.flags & (kFlagPatchPktGridX | kFlagPatchPktKernargVa | kFlagPatchPktHeader | kFlagMismatchNoopKd)) &&
        (a.verify_pkt_va == 0ull || (a.verify_pkt_va & 63ull) != 0ull)) return false;
    if ((a.flags & kFlagPatchPktGridX) && (a.wg_x == 0u || a.patched_grid_x == 0u || (a.patched_grid_x % a.wg_x) != 0u))
        return false;
    if ((a.flags & kFlagPatchPktKernargVa) && (a.verify_kernarg_va == 0ull || (a.verify_kernarg_va & 7ull) != 0ull))
        return false;
    if ((a.flags & kFlagMismatchNoopKd) && (!a.noop_kernel_object || (a.noop_kernel_object & 63ull))) return false;
    if (a.status_va && !valid_status_va(a.status_va)) return false;
    return separate_buffers(a);
}

}  // namespace vegajet::kapatch
