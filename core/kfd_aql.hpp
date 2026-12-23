// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/kfd_device.hpp"
#include "core/ds41_dspark_fast_draft.hpp"
#include "core/vj_preflight_guards.hpp"
#include "ops/kernels/vj_ds41_kapatch_abi.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace vegajet::kfd {

// VJ_AQL_PREBAKED=1 (default 0): pre-baked per-step packet templates + in-place kernarg word patching +
// AMDA §2.3 fence scopes. Off keeps the historical path byte-for-byte for clean silicon A/B runs.
inline bool aql_prebaked_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("VJ_AQL_PREBAKED");
        return e && std::strcmp(e, "1") == 0;
    }();
    // VJ_DS41_DSPARK_FAST_DRAFT=1 implies the pre-baked AQL replay path for the 3-stage DSpark draft block.
    return on || ds41_dspark_fast_draft::env_on();
}

inline bool aql_strict_agent_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("VJ_AQL_STRICT_AGENT");
        return e && std::strcmp(e, "1") == 0;
    }();
    return on;
}

// VJ_DS41_GPU_KAPATCH=1 requests a chained verify seed on eligible linear templates.
inline bool aql_gpu_kapatch_enabled() {
    return kapatch::env_enabled();
}

// Computes the exact GPU VA of AQL ring slot `(write_idx % ring_packets)`.
inline uint64_t aql_ring_slot_gpu_va(const KfdAqlQueue& q, uint64_t write_idx) {
    if (q.ring_buf.va == 0ull || q.ring_packets == 0u) return 0ull;
    const uint64_t slot = write_idx % static_cast<uint64_t>(q.ring_packets);
    return q.ring_buf.va + slot * sizeof(AqlDispatchPacket);
}

// Builds the AQL dispatch header published LAST by vj_ds41_kapatch on exact width match.
inline uint16_t build_verify_patch_header(bool barrier = true,
                                          uint16_t acquire = kFenceScopeAgent,
                                          uint16_t release = kFenceScopeAgent) {
    return make_aql_header(kPacketTypeKernelDispatch, barrier, acquire, release);
}

// Constructs the 1-Wave64 prebaked dispatch descriptor for vj_ds41_kapatch.
// Strictly intra-rank: barrier=1, system_collective=0, dynamic_lds_bytes=0, AGENT release.
inline AqlPrebakedDispatch make_kapatch_dispatch(const LoadedKernel* kapatch_kernel,
                                                 const kapatch::KapatchArgs* args) {
    AqlPrebakedDispatch d{};
    d.kernel = kapatch_kernel;
    d.grid_x = 64u;
    d.grid_y = 1u;
    d.grid_z = 1u;
    d.block_x = 64u;
    d.block_y = 1u;
    d.block_z = 1u;
    d.kernargs = args;
    d.kernarg_bytes = static_cast<uint32_t>(sizeof(kapatch::KapatchArgs));
    d.dynamic_lds_bytes = 0u;
    d.barrier = 1u;
    d.system_collective = 0u;
    d.rank_local = true;
    d.bar0_uc = 0u;
    return d;
}

// Only an explicit pre-submit fallback or a completed semantic miss can return to host verify.
// A transport error may have published work: poison before the caller can recycle any queue.
enum class KapatchOutcome { Ineligible, Miss, TokensValidated, TransportError };

// The packed allocation is did0 followed by five ID and five confidence words.
// Check the actual producer bindings, not a caller's inferred allocation size.
template<class RankT>
bool diagnostic_layout(const RankT& st) {
    constexpr size_t n = kapatch::kMaxDraftSlots;
    const uint64_t base = st.dspark_readback_va;
    if (!base || (base & 3) || base > UINT64_MAX - 43 || base != st.dspark_did0_va ||
        st.dspark_ids.size() != n || st.dspark_confidence.size() != n) return false;
    for (size_t j = 0; j < n; ++j)
        if (st.dspark_ids[j] != base + 4 * (1 + j) ||
            st.dspark_confidence[j] != base + 4 * (1 + n + j)) return false;
    return true;
}

// Check before initial zero uploads as well as dispatch. The arena binds exactly
// one status and six tokens; the loaded kernel descriptor is read-only.
inline bool diagnostic_scratch(uint64_t readback, uint64_t status, uint64_t tokens, uint64_t kd) {
    constexpr uint32_t nt = sizeof(uint32_t) * kapatch::kMaxVerifyM;
    constexpr uint32_t ns = sizeof(kapatch::KapatchStatus);
    constexpr uint32_t nr = sizeof(uint32_t) * (1 + 2 * kapatch::kMaxDraftSlots);
    return readback && readback <= UINT64_MAX - (nr - 1) && kapatch::valid_status_va(status) &&
        tokens && !(tokens & 3) && tokens <= UINT64_MAX - (nt - 1) && kd && !(kd & 63) &&
        kapatch::disjoint(status, ns, tokens, nt) && kapatch::disjoint(status, ns, readback, nr) &&
        kapatch::disjoint(tokens, nt, readback, nr) && kapatch::disjoint(status, ns, kd, 64) &&
        kapatch::disjoint(tokens, nt, kd, 64) && kapatch::disjoint(readback, nr, kd, 64);
}

// Standalone diagnostic retained for offline token-only ABI regression tests.
template<class DeviceT, class RankT>
KapatchOutcome diagnostic_kapatch_prebaked(DeviceT* dev, uint32_t rank, RankT& st,
                                         uint32_t anchor, uint32_t k, uint64_t vocab,
                                         const uint32_t* packed, size_t read_words,
                                         bool tree, bool round_v2, std::string* why) {
    using Result = KapatchOutcome;
    if (!aql_gpu_kapatch_enabled() || tree || round_v2 || !dev || !packed || !st.ds41_kapatch_ko ||
        rank != st.ds41_kapatch_rank || !diagnostic_layout(st) ||
        !kapatch::diagnostic_shape(kapatch::kMaxDraftSlots, k, vocab) ||
        read_words < 1 + k || read_words > 1 + 2 * kapatch::kMaxDraftSlots ||
        packed[0] != anchor || st.ds41_kapatch_epoch == UINT32_MAX) return Result::Ineligible;
    for (uint32_t j = 1; j <= k; ++j)
        if (packed[j] >= vocab) return Result::Ineligible;
    kapatch::KapatchArgs args{};
    args.readback_va = st.dspark_readback_va;
    args.tok_buf_va = st.ds41_kapatch_tok_va;
    args.status_va = st.ds41_kapatch_status_va;
    args.expected_anchor = anchor;
    args.vocab_size = static_cast<uint32_t>(vocab);
    args.slots = kapatch::kMaxDraftSlots;
    args.k_min = args.k_max = k;
    args.flags = kapatch::kFlagCheckAnchor | kapatch::kFlagWriteTokBuf;
    args.epoch = st.ds41_kapatch_epoch + 1;
    if (!kapatch::is_valid_kapatch_params(args)) return Result::Ineligible;
    const LoadedKernel* lk = dev->get_kernel(rank, "vj_ds41_kapatch");
    if (!lk || lk->kd_gpu_va != st.ds41_kapatch_ko || lk->kernarg_size < sizeof(args) ||
        !diagnostic_scratch(args.readback_va, args.status_va, args.tok_buf_va, lk->kd_gpu_va))
        return Result::Ineligible;
    st.ds41_kapatch_epoch = args.epoch;
    const auto fail = [&](const char* reason) {
        dev->quarantine_uncertain_submission();
        if (why) *why = reason;
        return Result::TransportError;
    };
    std::vector<AqlPrebakedDispatch> specs{make_kapatch_dispatch(lk, &args)};
    bool reuse = false;
    std::string detail;
    const uint64_t key = 0x4B41504154434831ull ^ (lk->kd_gpu_va * 0x9e3779b97f4a7c15ull);
    const auto pst = dev->submit_proposal_prebaked(rank, specs, &detail, true, &reuse, key);
    if (pst == PrebakedStatus::Fallback) return Result::Ineligible;
    if (pst != PrebakedStatus::Submitted) return fail(detail.empty() ? "submission failed" : detail.c_str());
    if (!dev->wait_idle(rank)) return fail("completion failed");
    kapatch::KapatchStatus status{};
    if (!dev->download_from_vram(rank, &status, args.status_va, sizeof status)) return fail("status read failed");
    if (!kapatch::diagnostic_complete(args, status)) return Result::Miss;
    uint32_t tokens[kapatch::kMaxVerifyM]{};
    if (!dev->download_from_vram(rank, tokens, args.tok_buf_va, status.verify_m * sizeof(uint32_t)))
        return fail("token read failed");
    return std::memcmp(tokens, packed, status.verify_m * sizeof(uint32_t)) == 0 ? Result::TokensValidated : Result::Miss;
}

// Called inside submit_group, before ANY rank can publish. Leave a hole only
// for the verify header; both the gate and noop retirement must be barriers.
inline bool park_kapatch_target(KfdAqlQueue& q, uint64_t target, const AqlPrebakedState& image, size_t count) {
    if (!q.ring_packets || q.deferred_hdr.size() != q.ring_packets || count < 4 ||
        q.next_write_idx != target + 2 || image.base_slot || image.slot_va.size() != count ||
        image.slot_va.back() != q.kernarg_va + (count - 1) * 1024ull) return false;
    const auto h = build_verify_patch_header(true, kFenceScopeSystem, kFenceScopeSystem);
    q.deferred_hdr[(target - 2) % q.ring_packets] = h;
    q.deferred_hdr[(target - 1) % q.ring_packets] = h;
    q.deferred_hdr[target % q.ring_packets] = 0;
    return true;
}

struct KapatchChain {
    struct Rank {
        kapatch::KapatchArgs gate{};
        kapatch::VerifySeed seed{};
        uint32_t grid_x = 0;
        kapatch::KapatchStatus completion{};
        uint32_t result[kapatch::kMaxVerifyM]{};
    };
    std::vector<Rank> ranks;
    bool submitted = false, consumed = false;
    uint32_t tokens[kapatch::kMaxVerifyM]{};

    bool matches(const int32_t* ids, uint32_t m, size_t nranks) const {
        return submitted && consumed && ids && nranks && ranks.size() == nranks && m <= kapatch::kMaxVerifyM &&
               m == ranks.front().seed.baked_m && !std::memcmp(tokens, ids, m * sizeof(uint32_t));
    }
};

// Called with the actual proposal specs. All rank-local targets are scratch-only:
// no collective or KV write until the host has checked every consumed epoch.
template<class DeviceT, class States>
bool dispatch_kapatch_prebaked(DeviceT* dev, const std::vector<uint32_t>& ids, States& states,
                                KapatchChain& chain, std::vector<std::vector<AqlPrebakedDispatch>>& specs) {
    using namespace kapatch;
    if (!dev || !aql_gpu_kapatch_enabled() || chain.submitted || ids.empty() || ids.size() > kMaxGpus ||
        ids.size() != states.size() || specs.size() != ids.size() || chain.ranks.size() != ids.size()) return false;
    const size_t n = specs.front().size();
    if (!n || n > preflight_guards::kAqlVerifyChunkCapPackets - 3) return false;
    for (size_t t = 0; t < ids.size(); ++t) {
        const auto rank = ids[t];
        auto& st = states[t];
        auto& b = chain.ranks[t];
        auto& a = b.gate;
        auto& v = b.seed;
        if (rank != st.ds41_kapatch_rank || !diagnostic_layout(st) || specs[t].size() != n ||
            !diagnostic_scratch(st.dspark_readback_va, st.ds41_kapatch_status_va, st.ds41_kapatch_tok_va,
                                st.ds41_kapatch_ko) || st.ds41_kapatch_epoch == UINT32_MAX ||
            !v.table || (v.table & 1) || v.cols < 4 || !v.streams || v.cols > UINT32_MAX / kMaxVerifyM / v.streams ||
            !b.grid_x || b.grid_x % 256 || b.grid_x < v.cols || !a.k_min || !a.vocab_size ||
            a.expected_anchor >= a.vocab_size || v.baked_m <= a.k_min || v.baked_m > 1 + a.k_max ||
            v.baked_m != chain.ranks[0].seed.baked_m) return false;
        const auto* gate = dev->get_kernel(rank, "vj_ds41_kapatch");
        const auto* retire = dev->get_kernel(rank, "vj_ds41_kapatch_retire");
        const auto* noop = dev->get_kernel(rank, "vj_ds41_kapatch_noop");
        const auto* verify = dev->get_kernel(rank, "vj_ds41_kapatch_verify");
        const auto valid = [](const LoadedKernel* k, size_t bytes) {
            return k && k->kd_gpu_va && !(k->kd_gpu_va & 63) && !k->group_segment_fixed_size &&
                   !k->private_segment_fixed_size && k->kernarg_size >= bytes && k->kernarg_size <= 1024;
        };
        if (!valid(gate, sizeof a) || gate->kd_gpu_va != st.ds41_kapatch_ko || !valid(retire, sizeof a) ||
            !valid(noop, sizeof v) || !valid(verify, sizeof v) || noop->kd_gpu_va == verify->kd_gpu_va ||
            noop->kernarg_size != verify->kernarg_size) return false;
        a.readback_va = st.dspark_readback_va;
        a.tok_buf_va = st.ds41_kapatch_tok_va;
        a.status_va = v.status = st.ds41_kapatch_status_va;
        a.epoch = v.epoch = st.ds41_kapatch_epoch + 1;
        a.slots = kMaxDraftSlots;
        a.baked_verify_m = v.baked_m;
        v.vocab = a.vocab_size;
        v.M = 0; v.tokens = 0;
        a.verify_pkt_va = dev->next_ring_packet_va(rank, n + 2);
        a.verify_kernarg_va = dev->kernarg_slot_va(rank, n + 2);
        a.verify_kernarg_bytes = sizeof v;
        a.ka_m_off = verify_m_offset;
        a.ka_tok_ptr_off = verify_tok_ptr_offset;
        a.valid_header = build_verify_patch_header(true, kFenceScopeSystem, kFenceScopeSystem);
        a.noop_kernel_object = noop->kd_gpu_va;
        a.flags = kChainFlags;
        if (!is_valid_kapatch_params(a)) return false;
        // Include the entire indexed BF16 table, not just the predicted rows.
        // The cols bound above makes the product fit uint64_t even for UINT32_MAX vocab.
        const uint64_t row = uint64_t(v.cols) * v.baked_m * 4;
        const uint64_t dst[] = {v.table, v.x, v.res, v.hc, v.premix};
        const uint64_t len[] = {uint64_t(v.vocab) * v.cols * 2, row, row, row * v.streams, 16ull * v.baked_m};
        for (size_t j = 0; j < std::size(dst); ++j) {
            if (!dst[j]) continue;
            if ((j && ((dst[j] & 3) || len[j] > UINT32_MAX)) || dst[j] > UINT64_MAX - len[j] ||
                !disjoint(dst[j], len[j], a.verify_pkt_va, 64) ||
                !disjoint(dst[j], len[j], a.verify_kernarg_va, sizeof v) ||
                !disjoint(dst[j], len[j], a.readback_va, 44) ||
                !disjoint(dst[j], len[j], a.tok_buf_va, 24) ||
                !disjoint(dst[j], len[j], a.status_va, sizeof(KapatchStatus)) ||
                !disjoint(dst[j], len[j], a.noop_kernel_object, 64)) return false;
            for (size_t i = 0; i < j; ++i)
                if (!disjoint(dst[j], len[j], dst[i], len[i])) return false;
        }
        specs[t].push_back(make_kapatch_dispatch(gate, &a));
        specs[t].push_back(make_kapatch_dispatch(retire, &a));
        AqlPrebakedDispatch d{};
        d.kernel = verify; d.grid_x = b.grid_x; d.grid_y = v.baked_m;
        d.kernargs = &v; d.kernarg_bytes = sizeof v;
        specs[t].push_back(d);
    }
    chain.submitted = dev->submit_group(ids.data(), ids.size(), n + 3, [&](size_t t) {
        return dev->stage_kapatch_chain(ids[t], specs[t]);
    }, true);
    if (chain.submitted) for (auto& st : states) ++st.ds41_kapatch_epoch;
    return chain.submitted;
}

// Only after the group's SYSTEM completion barriers. Never accept a gate-only
// success, stale status, divergent TP prefix or partial patch mask.
inline void collect_kapatch(KapatchChain& chain) {
    using namespace kapatch;
    chain.consumed = false;
    if (!chain.submitted || chain.ranks.empty()) return;
    for (const auto& b : chain.ranks) {
        const auto& a = b.gate;
        const auto& s = b.completion;
        if (s.status != kStatusConsumed || s.epoch != a.epoch || s.did0 != a.expected_anchor ||
            s.patched_mask != kChainMask || s.verify_m != a.baked_verify_m || s.kept != s.verify_m - 1 ||
            s.verify_m > kMaxVerifyM || s.kept < a.k_min || s.kept > a.k_max || s.patched_grid_x ||
            s.bad_slot != (s.kept < a.k_max ? s.kept : UINT32_MAX) || b.result[0] != a.expected_anchor ||
            std::memcmp(b.result, chain.ranks.front().result, s.verify_m * sizeof(uint32_t))) return;
    }
    std::memcpy(chain.tokens, chain.ranks.front().result, sizeof chain.tokens);
    chain.consumed = true;
}

// Exact CPU reference model matching ops/kernels/vj_ds41_kapatch.hip byte-for-byte.
// Used for offline unit tests and silicon parity checks.
inline kapatch::KapatchStatus patch_verify_packet_cpu_ref(
    const kapatch::KapatchArgs& a,
    const uint32_t* packed_readback,
    uint8_t* verify_pkt_bytes,
    uint8_t* verify_kernarg_bytes,
    uint32_t* tok_buf_out,
    size_t bound_kernarg_bytes = 0) {
    using namespace kapatch;
    KapatchStatus st{};
    st.epoch = a.epoch;
    st.bad_slot = 0xFFFFFFFFu;

    auto maybe_noop = [&]() -> uint32_t {
        if ((a.flags & kFlagMismatchNoopKd) && verify_pkt_bytes && a.noop_kernel_object != 0ull) {
            std::memcpy(verify_pkt_bytes + kAqlOffKernelObject, &a.noop_kernel_object, sizeof(uint64_t));
            return kPatchedMismatchNoop;
        }
        return 0u;
    };

    // Validate host pointers mirroring is_valid_kapatch_params().
    const bool valid_ptr = (packed_readback != nullptr) &&
        (!(a.flags & kFlagWriteTokBuf) || tok_buf_out != nullptr) &&
        (!(a.flags & (kFlagPatchKernargM | kFlagPatchKernargTokPtr)) ||
         (verify_kernarg_bytes && a.verify_kernarg_bytes <= bound_kernarg_bytes)) &&
        (!(a.flags & kFlagPatchPktHeader) || !(reinterpret_cast<uintptr_t>(verify_pkt_bytes) & 1u)) &&
        (!(a.flags & (kFlagPatchPktGridX | kFlagPatchPktKernargVa | kFlagPatchPktHeader | kFlagMismatchNoopKd)) ||
         verify_pkt_bytes != nullptr);
    // A CPU fixture can alias its backing memory even with distinct synthetic VAs.
    auto host = a;
    host.status_va = host.noop_kernel_object = 0; // returned by value / not dereferenced
    host.readback_va = reinterpret_cast<uintptr_t>(packed_readback);
    host.verify_pkt_va = reinterpret_cast<uintptr_t>(verify_pkt_bytes);
    host.verify_kernarg_va = reinterpret_cast<uintptr_t>(verify_kernarg_bytes);
    host.tok_buf_va = reinterpret_cast<uintptr_t>(tok_buf_out);
    if (!is_valid_kapatch_params(a) || !valid_ptr || !separate_buffers(host)) {
        st.status = kStatusBadParam;
        return st;
    }

    const uint32_t did0 = packed_readback[0];
    st.did0 = did0;

    if ((a.flags & kFlagCheckAnchor) && did0 != a.expected_anchor) {
        st.patched_mask = maybe_noop();
        st.status = kStatusAnchorMismatch;
        st.bad_slot = 0u;
        return st;
    }

    const bool use_conf = (a.flags & kFlagUseConfGate) != 0u;
    uint32_t kept = 0u;
    bool invalid_tok = false;
    double survival = 1.0;
    uint32_t draft_ids[kMaxDraftSlots] = {};

    for (uint32_t j = 0u; j < a.slots; ++j) {
        draft_ids[j] = packed_readback[1u + j];
    }
    for (uint32_t j = 0u; j < a.k_max; ++j) {
        const uint32_t tid = draft_ids[j];
        if (a.vocab_size != 0u && tid >= a.vocab_size) {
            st.bad_slot = j;
            invalid_tok = true;
            break;
        }
        if (use_conf) {
            float logit = 0.0f;
            std::memcpy(&logit, &packed_readback[1u + a.slots + j], sizeof(float));
            const float p = confidence_probability(logit);
            survival *= p;
            if (j >= a.k_min && (p < a.p_min || survival < a.surv_min)) {
                st.bad_slot = j;
                break;
            }
        }
        ++kept;
    }

    st.kept = kept;
    st.verify_m = 1u + kept;

    if (invalid_tok && (kept < a.k_min || a.flags == kChainFlags)) {
        st.patched_mask = maybe_noop();
        st.status = kStatusInvalidToken;
        return st;
    }
    if (!tokens_only(a) && st.verify_m != a.baked_verify_m) {
        st.patched_mask = maybe_noop();
        st.status = invalid_tok ? kStatusInvalidToken : kStatusWidthMismatch;
        return st;
    }

    uint32_t mask = 0u;
    if (a.flags & kFlagWriteTokBuf) {
        tok_buf_out[0] = did0;
        for (uint32_t j = 0u; j < kept; ++j) tok_buf_out[1u + j] = draft_ids[j];
        mask |= kPatchedTokBuf;
    }
    if (a.flags & kFlagPatchKernargM) {
        std::memcpy(verify_kernarg_bytes + a.ka_m_off, &st.verify_m, sizeof(uint32_t));
        mask |= kPatchedKernargM;
    }
    if (a.flags & kFlagPatchKernargTokPtr) {
        std::memcpy(verify_kernarg_bytes + a.ka_tok_ptr_off, &a.tok_buf_va, sizeof(uint64_t));
        mask |= kPatchedKernargTokPtr;
    }
    if (a.flags & kFlagPatchPktGridX) {
        std::memcpy(verify_pkt_bytes + kAqlOffGridSizeX, &a.patched_grid_x, sizeof(uint32_t));
        st.patched_grid_x = a.patched_grid_x;
        mask |= kPatchedPktGridX;
    }
    if (a.flags & kFlagPatchPktKernargVa) {
        std::memcpy(verify_pkt_bytes + kAqlOffKernargAddress, &a.verify_kernarg_va, sizeof(uint64_t));
        mask |= kPatchedPktKernargVa;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (a.flags & kFlagPatchPktHeader) {
        __atomic_store_n(reinterpret_cast<uint16_t*>(verify_pkt_bytes + kAqlOffHeader),
                         a.valid_header, __ATOMIC_RELEASE);
        mask |= kPatchedPktHeader;
    }
    st.patched_mask = mask;
    st.status = tokens_only(a) ? kStatusTokensOnly : kStatusPatched;
    return st;
}

// Read once per header build, not per packet. Change only with idle queues and
// invalidate_prebaked(): the cached packets include these scopes.
struct AqlFenceOptions {
    bool release_none, acq_none, acq_none_bar0;
    bool enabled() const { return release_none || acq_none || acq_none_bar0; }
    static AqlFenceOptions from_env() {
        auto on = [](const char* key) {
            const char* v = std::getenv(key);
            return v && std::strcmp(v, "1") == 0;
        };
        return {on("VJ_AQL_RELEASE_NONE"), on("VJ_AQL_ACQ_NONE"), on("VJ_AQL_ACQ_NONE_BAR0")};
    }
};

// AMDA §2.3 batch fence/barrier policy (graph.rs::assign_aql_batch_fences_and_barriers):
//   * barriers[0] = 1; a system-collective packet forces its own and the next packet's barrier bit;
//   * system acquire on packet 0, on/after any system collective, and under force_system;
//   * system release on the final wave (from its first packet to the end), on system collectives, and on
//     the packet(s) of the wave immediately preceding a system collective;
//   * AGENT/AGENT between ordinary intra-rank dispatches, acquire NONE when barrier is dropped mid-wave.
// Audited rank-local dispatches can use AGENT beside a collective. The collective itself synchronizes
// peer memory. Keep the system scopes at host boundaries and force the barriers around every collective.
// Rank-local overlaps keep AGENT acquire because they can still consume inputs from earlier waves.
// barriers[] is updated in place from in_barrier (pass copies if the caller needs the original).
inline void assign_aql_batch_fences(size_t n, uint8_t* barriers, const uint8_t* sys_coll, bool force_system,
                                    uint16_t* acquire, uint16_t* release, const uint8_t* rank_local = nullptr) {
    if (!n) return;
    const auto opt = AqlFenceOptions::from_env();
    barriers[0] = 1;
    for (size_t i = 0; i < n; ++i) {
        if (!sys_coll[i]) continue;
        barriers[i] = 1;
        if (i + 1 < n) barriers[i + 1] = 1;
    }
    size_t final_wave_start = 0;
    for (size_t i = 0; i < n; ++i)
        if (barriers[i]) final_wave_start = i;
    // next_wave_sys: every packet in the wave immediately before a system collective releases system scope.
    std::vector<uint8_t> next_wave_sys(n, 0);
    for (size_t j = 0; j < n; ++j) {
        if (!sys_coll[j] || j == 0) continue;
        size_t ws = j - 1;
        while (ws > 0 && !barriers[ws]) --ws;
        for (size_t p = ws; p < j; ++p) next_wave_sys[p] = 1;
    }
    for (size_t i = 0; i < n; ++i) {
        const bool sc = sys_coll[i] != 0;
        const bool local = rank_local && rank_local[i];
        const bool after_sc = i > 0 && sys_coll[i - 1] != 0;
        if (force_system || i == 0 || sc || (after_sc && (!local || opt.acq_none))) acquire[i] = kFenceScopeSystem;
        else if (opt.acq_none || (!barriers[i] && (!local || opt.acq_none_bar0))) acquire[i] = kFenceScopeNone;
        else acquire[i] = kFenceScopeAgent;
        if (force_system || i >= final_wave_start || sc || (next_wave_sys[i] && (!local || opt.release_none)))
            release[i] = kFenceScopeSystem;
        else release[i] = opt.release_none ? kFenceScopeNone : kFenceScopeAgent;
    }
}

// Default strict batched-verify fence policy (VEGAJET_DS41_VERIFY / legacy M=4 verify):
//   * BAR0 / cross-rank system collectives (system_collective = 1) keep SYSTEM acquire + release;
//   * every ordinary intra-rank dispatch uses AGENT acquire + release (never SYSTEM);
//   * a system collective still forces its own and the next packet's barrier bit (AMDA §2.3 safety),
//     and barrier[0] stays set so packet 0 waits for the previous submission's completion barrier.
// Unlike assign_aql_batch_fences(), this does NOT spread SYSTEM scope to the packet before/after a
// collective or to packet 0/final wave: in a 1,602-packet M=4 verify batch that difference is ~400+
// cross-PCIe L2 flushes. The closing BARRIER_AND completion packet remains SYSTEM/SYSTEM.
// W71/W72 (VJ_AQL_VERIFY_BAR0_AGENT=1, default off): the batched-verify twin of VJ_AQL_RAW_BAR0_AGENT. Every
// DS41 verify BAR0 collective (AR V5 / ar_post_m / PMC down AR / engram gather M / head tropical argmax) exchanges
// data ONLY through the per-rank RankState::rx / ::flag P2P mailbox; when every rank got that mailbox from
// peer_buffers() (RankState::rx_uc) it is MTYPE_UC on all GPUs, so the packet-level SYSTEM L2 writeback/invalidate
// pair buys nothing (same argument as assign_aql_raw_fast_fences below). agent_ok[i] != 0 marks such an audited
// collective; anything else (missing bit, other transport) keeps SYSTEM/SYSTEM. Barrier bits are unchanged and
// the closing BARRIER_AND stays SYSTEM/SYSTEM, so host-visible results (argmax pairs, IoBlock status) are covered.
inline bool aql_verify_bar0_agent_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("VJ_AQL_VERIFY_BAR0_AGENT");
        return e && std::strcmp(e, "1") == 0;
    }();
    return on;
}

inline void assign_aql_verify_fences(size_t n, uint8_t* barriers, const uint8_t* sys_coll,
                                     uint16_t* acquire, uint16_t* release,
                                     const uint8_t* agent_ok = nullptr, bool bar0_agent = false) {
    if (!n) return;
    const auto opt = AqlFenceOptions::from_env();
    if (barriers) {
        barriers[0] = 1;
        for (size_t i = 0; i < n; ++i) {
            if (!sys_coll || !sys_coll[i]) continue;
            barriers[i] = 1;
            if (i + 1 < n) barriers[i + 1] = 1;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        // Barrier bits (above) and the acq_none boundary keep the raw collective flag; only the scope drops.
        const bool sc = sys_coll && sys_coll[i] != 0 && !(bar0_agent && agent_ok && agent_ok[i]);
        const bool boundary = i == 0 || (sys_coll && sys_coll[i - 1]);
        if (sc || (opt.acq_none && boundary)) acquire[i] = kFenceScopeSystem;
        else if (opt.acq_none || (opt.acq_none_bar0 && barriers && !barriers[i])) acquire[i] = kFenceScopeNone;
        else acquire[i] = kFenceScopeAgent;
        release[i] = sc ? kFenceScopeSystem : (opt.release_none ? kFenceScopeNone : kFenceScopeAgent);
    }
}

// VJ_AQL_RAW_BAR0_AGENT=1 (default off): the raw fast replay gives AGENT/AGENT fences to system collectives whose
// only cross-agent memory is the MTYPE_UC P2P mailbox (AqlPrebakedDispatch::bar0_uc). Rationale (W70):
//   * gfx906 maps COHERENT / UNCACHED BOs MTYPE_UC on every GPU (gmc_v9_0_get_coherence_flags, default branch),
//     so no GPU's L2 can ever hold a mailbox line: a packet-level L2 writeback/invalidate cannot change what a
//     peer or this GPU reads from the mailbox;
//   * the BAR0 exchange happens INSIDE the kernel (vj_bar0_direct_push.hiph R1-R3: glc|slc payload stores,
//     vmcnt(0) + __threadfence_system before the flag store, nontemporal polls + L1 invalidate after), i.e. while
//     the packet is running -- a fence at packet start/end is ordered neither before nor after that exchange;
//   * same-GPU producer/consumer edges around the collective only need AGENT (L2 is the agent coherence point);
//   * host-visible results stay covered by the SYSTEM/SYSTEM BARRIER_AND that closes every slice/token.
// The barrier bits are unchanged (the collective and its successor still wait for all earlier packets).
inline bool aql_raw_bar0_agent_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("VJ_AQL_RAW_BAR0_AGENT");
        return e && std::strcmp(e, "1") == 0;
    }();
    return on;
}

// Raw M=1 fast replay: SYSTEM scope ONLY on BAR0 system collectives; every ordinary
// intra-rank dispatch is strictly AGENT acquire + AGENT release (never NONE), while
// collectives keep their own barrier and force the following packet's barrier bit.
// The closing BARRIER_AND completion packet remains SYSTEM/SYSTEM.
// NOTE: VJ_AQL_RELEASE_NONE / VJ_AQL_ACQ_NONE / VJ_AQL_ACQ_NONE_BAR0 are NOT read here (AqlFenceOptions only feeds
// assign_aql_batch_fences / assign_aql_verify_fences): on the promoted Raw path those toggles are no-ops.
// agent_ok[i] != 0 (with VJ_AQL_RAW_BAR0_AGENT=1) downgrades an audited UC-mailbox collective to AGENT/AGENT.
inline void assign_aql_raw_fast_fences(size_t n, uint8_t* barriers, const uint8_t* sys_coll,
                                       uint16_t* acquire, uint16_t* release,
                                       const uint8_t* agent_ok = nullptr, bool bar0_agent = false) {
    if (!n) return;
    if (barriers) {
        barriers[0] = 1;
        for (size_t i = 0; i < n; ++i) {
            if (!sys_coll || !sys_coll[i]) continue;
            barriers[i] = 1;
            if (i + 1 < n) barriers[i + 1] = 1;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        const bool sc = sys_coll && sys_coll[i] != 0 && !(bar0_agent && agent_ok && agent_ok[i]);
        acquire[i] = sc ? kFenceScopeSystem : kFenceScopeAgent;
        release[i] = sc ? kFenceScopeSystem : kFenceScopeAgent;
    }
}

struct AqlFenceScopeCounts {
    size_t packets = 0;
    size_t system_acquire = 0, agent_acquire = 0, none_acquire = 0;
    size_t system_release = 0, agent_release = 0, none_release = 0;
};

inline AqlFenceScopeCounts count_aql_fence_scopes(size_t n, const uint16_t* acquire, const uint16_t* release) {
    AqlFenceScopeCounts c;
    c.packets = n;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t a = acquire ? acquire[i] : kFenceScopeAgent;
        const uint16_t r = release ? release[i] : kFenceScopeAgent;
        if (a == kFenceScopeSystem) ++c.system_acquire;
        else if (a == kFenceScopeAgent) ++c.agent_acquire;
        else ++c.none_acquire;
        if (r == kFenceScopeSystem) ++c.system_release;
        else if (r == kFenceScopeAgent) ++c.agent_release;
        else ++c.none_release;
    }
    return c;
}

inline std::vector<uint16_t> prebaked_dispatch_headers(const AqlPrebakedDispatch* launches, size_t n,
                                                       bool strict_verify_fences = false,
                                                       bool strict_agent = false,
                                                       AqlFenceScopeCounts* counts = nullptr,
                                                       bool force_packet0_system = false,
                                                       bool verify_bar0_agent = false) {
    std::vector<uint8_t> barriers(n), sysc(n), local(n), uc(n);
    for (size_t i = 0; i < n; ++i) {
        barriers[i] = launches[i].barrier;
        sysc[i] = launches[i].system_collective;
        local[i] = launches[i].rank_local;
        uc[i] = launches[i].bar0_uc;
    }
    std::vector<uint16_t> acquire(n), release(n);
    if (strict_verify_fences || strict_agent)
        // W72: the UC-mailbox downgrade is only offered to the strict verify policy (never to strict_agent M=1).
        assign_aql_verify_fences(n, barriers.data(), sysc.data(), acquire.data(), release.data(), uc.data(),
                                 strict_verify_fences && verify_bar0_agent);
    else
        assign_aql_batch_fences(n, barriers.data(), sysc.data(), false, acquire.data(), release.data(), local.data());
    // Raw replay starts at a host boundary (or after a completed chunk).
    if (strict_agent && n) acquire[0] = kFenceScopeSystem;
    // VJ_VRAM_KERNARG=2 (MTYPE_NC, L2-cacheable): the first packet of every window always takes a SYSTEM
    // acquire so stale L2 kernarg lines from the previous token can never be consumed.
    if (force_packet0_system && n) acquire[0] = kFenceScopeSystem;
    if (counts) *counts = count_aql_fence_scopes(n, acquire.data(), release.data());
    for (size_t i = 0; i < n; ++i)
        acquire[i] = make_aql_header(kPacketTypeKernelDispatch, barriers[i] != 0, acquire[i], release[i]);
    return acquire;
}

inline std::vector<uint16_t> prebaked_raw_fast_headers(const AqlPrebakedDispatch* launches, size_t n,
                                                       AqlFenceScopeCounts* counts = nullptr,
                                                       bool force_packet0_system = false,
                                                       bool bar0_agent = aql_raw_bar0_agent_enabled(),
                                                       size_t* barrier_free = nullptr) {
    std::vector<uint8_t> barriers(n), sysc(n), uc(n);
    for (size_t i = 0; i < n; ++i) {
        barriers[i] = launches[i].barrier;
        sysc[i] = launches[i].system_collective;
        uc[i] = launches[i].bar0_uc;
    }
    std::vector<uint16_t> acquire(n), release(n);
    assign_aql_raw_fast_fences(n, barriers.data(), sysc.data(), acquire.data(), release.data(), uc.data(), bar0_agent);
    if (barrier_free) {
        *barrier_free = 0;
        for (size_t i = 0; i < n; ++i) *barrier_free += barriers[i] == 0;
    }
    // VJ_VRAM_KERNARG=2 (MTYPE_NC, L2-cacheable): the first packet of every token window still
    // takes SYSTEM acquire so stale L2 kernarg lines from the previous token cannot be consumed.
    if (force_packet0_system && n) acquire[0] = kFenceScopeSystem;
    if (counts) *counts = count_aql_fence_scopes(n, acquire.data(), release.data());
    for (size_t i = 0; i < n; ++i)
        acquire[i] = make_aql_header(kPacketTypeKernelDispatch, barriers[i] != 0, acquire[i], release[i]);
    return acquire;
}

inline uint16_t prebaked_completion_header() {
    return make_aql_header(kPacketTypeBarrierAnd, true, kFenceScopeSystem, kFenceScopeSystem);
}

// Single host producer per queue. The CP may inspect a packet as soon as its
// header becomes valid, even before the next doorbell: publish the header last.
inline void aql_publish_header(uint16_t* header, uint16_t value) {
    __atomic_store_n(header, value, __ATOMIC_RELEASE);
}

// Plasm-style <1 ms AQL kernel_object hot-swap (--warm-arms): update the pre-baked dispatch templates of an
// already-loaded model in place instead of rebuilding the ring or cold-reloading weights. Preflight is fail-closed:
//   * new_kernel_object != 0 (and every target packet carries a non-zero kernel_object);
//   * old/new kernarg_size are identical (the baked kernarg slots stay ABI-compatible);
//   * every packet grid_x is a work-item count divisible by workgroup_size_x;
//   * the new .hsaco matches the directory's SHA256SUMS manifest (verify_hsaco_manifest).
// Fences (AGENT/SYSTEM acquire/release, barrier bit), kernarg addresses, geometry and every other packet byte are
// preserved: only the 8-byte kernel_object field is written, and only after every packet has been validated.
struct AqlKernelHotswapResult {
    bool ok = false;
    size_t patched = 0;
    std::string sha256_hex;
    std::string why;
};

inline AqlKernelHotswapResult preflight_aql_kernel_hotswap(
    uint64_t new_kernel_object, uint32_t old_kernarg_size, uint32_t new_kernarg_size,
    const preflight_guards::ManifestCheck& manifest) {
    AqlKernelHotswapResult r;
    if (!manifest.ok) {
        r.why = "kernel hot-swap: SHA256SUMS preflight failed: " +
                (manifest.why.empty() ? std::string("manifest not valid") : manifest.why);
        return r;
    }
    if (new_kernel_object == 0) {
        r.why = "kernel hot-swap: new kernel_object == 0";
        return r;
    }
    if (old_kernarg_size != new_kernarg_size) {
        r.why = "kernel hot-swap: kernarg_size mismatch (old=" + std::to_string(old_kernarg_size) +
                " new=" + std::to_string(new_kernarg_size) + ")";
        return r;
    }
    r.ok = true;
    r.sha256_hex = manifest.sha256_hex;
    return r;
}

inline AqlKernelHotswapResult preflight_aql_kernel_hotswap(
    uint64_t new_kernel_object, uint32_t old_kernarg_size, uint32_t new_kernarg_size,
    const std::string& new_hsaco_path, const std::string& manifest_override = {}) {
    const auto manifest = preflight_guards::verify_hsaco_manifest(new_hsaco_path, manifest_override);
    return preflight_aql_kernel_hotswap(new_kernel_object, old_kernarg_size, new_kernarg_size, manifest);
}

// Validation pass for a packet range: no byte is modified unless the complete range passes.
inline AqlKernelHotswapResult preflight_prebaked_kernel_object_patch(
    const AqlDispatchPacket* packets, size_t packet_count, uint64_t old_kernel_object,
    uint64_t new_kernel_object, uint32_t old_kernarg_size, uint32_t new_kernarg_size,
    const preflight_guards::ManifestCheck& manifest) {
    AqlKernelHotswapResult r =
        preflight_aql_kernel_hotswap(new_kernel_object, old_kernarg_size, new_kernarg_size, manifest);
    if (!r.ok) return r;
    if (old_kernel_object == 0) {
        r.ok = false;
        r.why = "kernel hot-swap: old kernel_object == 0";
        return r;
    }
    if (!packets || packet_count == 0) {
        r.ok = false;
        r.why = "kernel hot-swap: no pre-baked AQL packets to patch";
        return r;
    }
    size_t matches = 0;
    for (size_t i = 0; i < packet_count; ++i) {
        const auto& pkt = packets[i];
        if (pkt.kernel_object == 0) {
            r.ok = false;
            r.why = "kernel hot-swap: packet " + std::to_string(i) + " kernel_object == 0";
            return r;
        }
        if (const auto g = preflight_guards::check_batch_grid_x(pkt.grid_size_x, pkt.workgroup_size_x); !g.ok) {
            r.ok = false;
            r.why = "kernel hot-swap: packet " + std::to_string(i) + ": " + g.why;
            return r;
        }
        if (pkt.kernel_object == old_kernel_object) ++matches;
    }
    if (matches == 0) {
        r.ok = false;
        r.why = "kernel hot-swap: no pre-baked packet references the old kernel_object";
        return r;
    }
    r.patched = matches;
    return r;
}

// In-place kernel_object patch (old -> new) across a synthetic ring or pre-baked packet array. Transactional:
// validation completes first, then only matching packets' kernel_object fields are published in place.
inline AqlKernelHotswapResult patch_prebaked_kernel_object(
    AqlDispatchPacket* packets, size_t packet_count, uint64_t old_kernel_object,
    uint64_t new_kernel_object, uint32_t old_kernarg_size, uint32_t new_kernarg_size,
    const preflight_guards::ManifestCheck& manifest) {
    auto r = preflight_prebaked_kernel_object_patch(packets, packet_count, old_kernel_object, new_kernel_object,
                                                    old_kernarg_size, new_kernarg_size, manifest);
    if (!r.ok) return r;
    for (size_t i = 0; i < packet_count; ++i) {
        if (packets[i].kernel_object == old_kernel_object)
            __atomic_store_n(&packets[i].kernel_object, new_kernel_object, __ATOMIC_RELEASE);
    }
    return r;
}

inline AqlKernelHotswapResult patch_prebaked_kernel_object(
    AqlDispatchPacket* packets, size_t packet_count, uint64_t old_kernel_object,
    uint64_t new_kernel_object, uint32_t old_kernarg_size, uint32_t new_kernarg_size,
    const std::string& new_hsaco_path, const std::string& manifest_override = {}) {
    const auto manifest = preflight_guards::verify_hsaco_manifest(new_hsaco_path, manifest_override);
    return patch_prebaked_kernel_object(packets, packet_count, old_kernel_object, new_kernel_object,
                                        old_kernarg_size, new_kernarg_size, manifest);
}

inline AqlKernelHotswapResult patch_prebaked_kernel_object(
    std::vector<AqlDispatchPacket>& packets, uint64_t old_kernel_object,
    uint64_t new_kernel_object, uint32_t old_kernarg_size, uint32_t new_kernarg_size,
    const std::string& new_hsaco_path, const std::string& manifest_override = {}) {
    return patch_prebaked_kernel_object(packets.data(), packets.size(), old_kernel_object, new_kernel_object,
                                        old_kernarg_size, new_kernarg_size, new_hsaco_path, manifest_override);
}

// Pre-baked state overload: patches the packet templates and repoints the baked launch spec entries at `new_kernel`.
inline AqlKernelHotswapResult patch_prebaked_kernel_object(
    AqlPrebakedState& state, const LoadedKernel& old_kernel, const LoadedKernel& new_kernel,
    const std::string& new_hsaco_path, const std::string& manifest_override = {}) {
    if (state.packets.size() != state.spec.size()) {
        AqlKernelHotswapResult r;
        r.why = "kernel hot-swap: pre-baked packet/spec size mismatch";
        return r;
    }
    auto r = patch_prebaked_kernel_object(state.packets.data(), state.packets.size(), old_kernel.kd_gpu_va,
                                          new_kernel.kd_gpu_va, old_kernel.kernarg_size, new_kernel.kernarg_size,
                                          new_hsaco_path, manifest_override);
    if (!r.ok) return r;
    state.packet_id = 0; // mutating a template retires its raw ring transition identity
    state.recorded_epoch = 0; // replacement may contribute a new name to this epoch
    for (auto& sp : state.spec) {
        if (sp.kernel == &old_kernel || (sp.kernel && sp.kernel->kd_gpu_va == old_kernel.kd_gpu_va))
            sp.kernel = &new_kernel;
    }
    return r;
}

// Packet-0 acquire policy: MTYPE_NC kernargs (VJ_VRAM_KERNARG=2) are L2-cacheable non-coherent lines. The
// token-end BARRIER_AND completion packet is SYSTEM/SYSTEM, and every new publish window also forces its first
// dispatch packet to SYSTEM acquire so stale L2 kernarg lines can never be read across tokens.
inline uint16_t aql_effective_acquire(uint16_t acquire, bool first_in_window, uint8_t kernarg_vram) {
    return (kernarg_vram == 2 && first_in_window) ? kFenceScopeSystem : acquire;
}

// VJ_VRAM_KERNARG / VJ_VRAM_AQL_RING: make every host write to a CPU-visible VRAM BO (kernarg ring and/or AQL
// packet ring) visible to the GPU (HBM) before any packet that references it can become valid. sfence drains the CPU
// write-combining buffers onto PCIe; the HDP flush register write (same PCIe function, posted, so ordered behind the
// WC writes) pushes the HDP write path to memory; the UC read-back cannot pass those posted writes, so when it
// returns they and the flush are complete (amdgpu's own hdp_v4_0_flush_hdp is write + read of the same register).
// Without the remap page only the read-back is done.
inline void aql_flush_vram_writes(KfdAqlQueue& q) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_sfence();
#endif
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (q.hdp_flush) {
        *q.hdp_flush = 0u;
        (void)*q.hdp_flush;
    }
    if (q.kernarg_probe) (void)*q.kernarg_probe;
    if (q.ring_probe) (void)*q.ring_probe;
    // x86 TSO: no later store (header, write_ptr, doorbell) becomes visible before these loads complete.
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (q.kernarg_dirty) ++q.kernarg_flushes;
    if (q.ring_dirty) ++q.ring_flushes;
    q.kernarg_dirty = false;
    q.ring_dirty = false;
}

// Backwards-compatible name: flushes whichever VRAM rings are dirty.
inline void aql_flush_vram_kernargs(KfdAqlQueue& q) { aql_flush_vram_writes(q); }

// Parked headers for [deferred_begin, next_write_idx), in ring order, with the write-combining flush ordered
// according to the ring medium:
//   * GTT ring (q.ring_vram == 0): flush the VRAM kernargs first, then publish headers into coherent GTT memory.
//   * VRAM ring (q.ring_vram == 1): publish the parked headers into the WC ring first, then flush ring + kernarg
//     writes together; the caller only writes write_ptr/doorbell after this returns, so the CP can never
//     observe a valid header or payload before it is in HBM.
inline void aql_release_deferred(KfdAqlQueue& q) {
    const bool have_hdr = q.deferred_hdr.size() == q.ring_packets;
    const bool flush_k = q.kernarg_vram && q.kernarg_dirty;
    const bool flush_r = q.ring_vram && q.ring_dirty;
    if (!have_hdr && !flush_k && !flush_r) return;
    auto* pkts = reinterpret_cast<AqlDispatchPacket*>(q.ring_buf.host_ptr);
    if (q.ring_vram) {
        bool wrote_hdr = false;
        if (have_hdr) {
            for (uint64_t i = q.deferred_begin; i < q.next_write_idx; ++i) {
                const uint32_t s = static_cast<uint32_t>(i % q.ring_packets);
                if (const uint16_t h = q.deferred_hdr[s]) {
                    q.deferred_hdr[s] = 0;
                    aql_publish_header(&pkts[s].header, h);
                    wrote_hdr = true;
                }
            }
            q.deferred_begin = q.next_write_idx;
        }
        if (flush_k || flush_r || wrote_hdr) aql_flush_vram_writes(q);
        return;
    }
    if (flush_k) aql_flush_vram_writes(q);
    if (!have_hdr) return;
    // A publish window can straddle the ring end. Divide once per contiguous
    // run, not once per dispatch. Preserve holes and release in queue order.
    for (uint64_t i = q.deferred_begin; i != q.next_write_idx;) {
        const uint32_t slot = static_cast<uint32_t>(i % q.ring_packets);
        const uint32_t run = std::min<uint64_t>(q.next_write_idx - i, q.ring_packets - slot);
        for (uint32_t s = slot; s < slot + run; ++s) {
            if (const uint16_t h = q.deferred_hdr[s]) {
                q.deferred_hdr[s] = 0;
                aql_publish_header(&pkts[s].header, h);
            }
        }
        i += run;
    }
    q.deferred_begin = q.next_write_idx;
}

inline bool aql_publish_packets(KfdAqlQueue& q) {
    q.staged_packets = 0;  // this publish drains every staged packet: the window restarts empty
    if (!q.write_ptr || !q.doorbell) return false;
    if (__atomic_load_n(q.write_ptr, __ATOMIC_ACQUIRE) == q.next_write_idx) return true;
    aql_release_deferred(q);
    // Do not test next_write_idx == 0: a nonempty queue can wrap through zero.
    __atomic_store_n(q.write_ptr, q.next_write_idx, __ATOMIC_RELEASE);
    __atomic_store_n(q.doorbell, q.next_write_idx - 1u, __ATOMIC_RELEASE);
    q.ring_guard.reset_on_publish();   // this publish drained every staged packet: the D2 window restarts empty
    return true;
}

// Packet consumption is NOT kernel completion. Only zero is success; negative
// signals indicate protocol failure. Timeout never cancels work or frees args.
inline bool aql_wait_completion(const KfdAqlQueue& q, uint64_t timeout_us) {
    if (!q.completion_sig) return false;
    const auto start = std::chrono::steady_clock::now();
    uint32_t spins = 0;
    for (;;) {
        const auto value = __atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE);
        if (value == 0) return true;
        if (value < 0) return false;
        if ((spins++ & 1023u) == 0u) {
            const auto elapsed =
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
            if (static_cast<uint64_t>(elapsed) >= timeout_us) return false;
        }
#if defined(__x86_64__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
}

} // namespace vegajet::kfd
