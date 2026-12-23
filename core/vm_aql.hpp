// SPDX-License-Identifier: AGPL-3.0-only
// Single-submit AQL token ring: every launch of one decoded token (the TokenPlan of core/vm_layer_program) is written
// into the queue ring in order, then ONE write-pointer store and ONE doorbell publish the whole token.
//   * every dispatch packet carries the barrier bit, so the CP runs them strictly in order (each launch's inputs are
//     the previous launch's outputs) without a host round trip in between;
//   * acquire is system scope on the first packet only (host-written kernargs / inputs), agent scope after it;
//     release is agent scope on the dispatches; a trailing BARRIER_AND packet with system acquire + release carries
//     the completion signal, so the host sees exactly one signal per token;
//   * bodies are written first, each header is published last with a release store (core/kfd_aql.hpp), so the CP
//     never reads a half-written packet even if it races ahead of the doorbell;
//   * the ring must have room for the whole token (launches + 1); otherwise nothing is written and the call fails, so
//     a token is never half-submitted.
// Builds on the runtime's packet layout and helpers (core/kfd_device.hpp, core/kfd_aql.hpp); CPU-testable against a
// queue whose ring and doorbell live in host memory.
#pragma once

#include "core/kfd_aql.hpp"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace vegajet::kfd {

struct TokenLaunch {
    uint64_t kernel_object = 0;  // kernel descriptor VA
    uint64_t kernarg = 0;        // kernarg VA (VjVmOpDesc* program, num_ops, cache_policy, status)
    uint32_t grid_x = 0;         // work-items
    uint16_t workgroup_x = 256;
    uint32_t group_segment = 0;
    // C2 barrier-free chaining (VJ_AQL_CHAIN=1, default off; see aql_chain_link). 0 = not chain-capable.
    uint64_t chain_done = 0;  // this launch's done line: every WG arrives here last when kChainPolicyArrive is set
    uint64_t chain_wait = 0;  // the done line this launch polls before its body when kChainPolicyWait is set
    // Standalone (non-bytecode) dispatches (vmplan::is_standalone: vj_kda_recur_chunk_kernel,
    // vj_ling_group_router_top8_kernel, vj_ling_kq_*): their by-value kernarg struct (direct_bytes, == the ELF
    // hidden_block_count_x offset) replaces the 24 B VM kernarg; `kernarg` then names a device copy of the struct
    // followed by its v5 implicit block. grid_y > 1: a 2-D grid (one y row per selected expert). Never chained.
    uint32_t grid_y = 1;
    uint32_t grid_z = 1;         // workgroups along z (DS41 wo_a); 1 everywhere else
    const uint8_t* direct_kernarg = nullptr;  // host bytes owned by the engine's RankState (stable)
    uint32_t direct_bytes = 0;
    // True for a BAR0 AllReduce / cross-rank system collective launch (AMDA §2.3 system fence boundary).
    uint8_t system_collective = 0;
    // BAR0 preflight metadata (core/vj_preflight_guards.hpp): kind, flag-tile count, epoch and primary VA.
    uint8_t bar0_collective = 0;
    uint8_t bar0_tropical = 0;
    uint16_t bar0_pad = 0;
    uint32_t bar0_tiles = 0;
    uint32_t bar0_epoch = 0;
    uint32_t bar0_epoch_stream = 0;
    uint32_t bar0_epoch_off = 0xffffffffu;  // byte offset in direct_kernarg when the epoch is read live
    uint64_t bar0_va = 0;
    bool rank_local = false;    // For audited standalone dispatches with rank-local operands.
    // BAR0 collective whose ONLY cross-agent memory is the MTYPE_UC P2P mailbox (RankState::rx_uc on this rank).
    // Consumed by VJ_AQL_RAW_BAR0_AGENT=1 (core/kfd_aql.hpp assign_aql_raw_fast_fences).
    uint8_t bar0_uc = 0;
};

// C2 chaining. Packet i of one submission may drop the AQL barrier bit only if the launch right before it in the
// SAME submission publishes exactly the done line packet i waits on. Everything else keeps barrier=1, so a split,
// reordered or partial submission (serialized X-Ray, VJ_VM_SYNC, skip_head, straight-pass rewrites) can never
// leave a waiter without its producer. Packet 0 always waits for the previous token's BARRIER_AND.
// The kernel side lives in vj_hy4_{mla_straight,straight,post_straight}.hip (kChainWait/kChainArrive there).
constexpr uint32_t kChainPolicyWait = 1u << 24;    // kernarg cache_policy bit: poll chain_wait before the body
constexpr uint32_t kChainPolicyArrive = 1u << 25;  // kernarg cache_policy bit: arrive on chain_done at the end
// GCC 13 jump-threads aql_chain_policy(v, i) on a compile-time 1-element vector into a bogus -Warray-bounds for the
// i + 1 probe, although the bounds check above it makes that path dead; silence only this function.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
#endif
inline bool aql_chain_link(const std::vector<TokenLaunch>& l, size_t i) {
    return i > 0 && i < l.size() && l[i].chain_wait != 0 && l[i].chain_wait == l[i - 1].chain_done;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
// Policy bits to OR into launch i's kernarg for this submission (0 when neither neighbour links).
inline uint32_t aql_chain_policy(const std::vector<TokenLaunch>& l, size_t i) {
    return (aql_chain_link(l, i) ? kChainPolicyWait : 0u) | (aql_chain_link(l, i + 1) ? kChainPolicyArrive : 0u);
}
inline bool aql_chain_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("VJ_AQL_CHAIN");
        return e && std::strcmp(e, "1") == 0;
    }();
    return on;
}

inline bool aql_submit_token(KfdAqlQueue& q, const std::vector<TokenLaunch>& launches, uint64_t completion_signal_va,
                             std::string* why, bool chain = false) {
    const auto fail = [why](const char* w) {
        if (why) *why = w;
        return false;
    };
    if (!q.ring_buf.host_ptr || !q.write_ptr || !q.doorbell || q.ring_packets == 0) return fail("queue not initialised");
    if (launches.empty()) return fail("empty token");
    const uint64_t need = launches.size() + 1u;
    const uint64_t rd = q.read_ptr ? __atomic_load_n(q.read_ptr, __ATOMIC_ACQUIRE) : q.next_write_idx;
    if (q.next_write_idx - rd + need > q.ring_packets) return fail("ring has no room for the whole token");
    auto* ring = reinterpret_cast<AqlDispatchPacket*>(q.ring_buf.host_ptr);
    for (size_t i = 0; i < launches.size(); ++i) {
        const TokenLaunch& l = launches[i];
        AqlDispatchPacket* pkt = ring + ((q.next_write_idx + i) % q.ring_packets);
        pkt->setup = l.grid_z > 1 ? 3 : l.grid_y > 1 ? 2 : 1;  // 1-D, 2-D (standalone expert dispatch) or 3-D (DS41 wo_a)
        pkt->workgroup_size_x = l.workgroup_x;
        pkt->workgroup_size_y = 1;
        pkt->workgroup_size_z = 1;
        pkt->reserved0 = 0;
        pkt->grid_size_x = l.grid_x;
        pkt->grid_size_y = l.grid_y ? l.grid_y : 1;
        pkt->grid_size_z = l.grid_z ? l.grid_z : 1;
        pkt->private_segment_size = 0;  // every VM kernel is gated to 0 B private segment
        pkt->group_segment_size = l.group_segment;
        pkt->kernel_object = l.kernel_object;
        pkt->kernarg_address = l.kernarg;
        pkt->reserved2 = 0;
        pkt->completion_signal = 0;
    }
    // trailing barrier packet with the token's completion signal (layout per core/kfd_runtime.cpp submit_batch)
    {
        auto* raw = reinterpret_cast<uint64_t*>(ring + ((q.next_write_idx + launches.size()) % q.ring_packets));
        auto* raw16 = reinterpret_cast<uint16_t*>(raw);
        raw16[1] = raw16[2] = raw16[3] = 0;
        for (int i = 1; i < 7; ++i) raw[i] = 0;
        raw[7] = completion_signal_va;
    }
    const bool tuning = AqlFenceOptions::from_env().enabled();
    bool use_policy = tuning;
    for (const auto& l : launches) use_policy |= l.system_collective != 0u;
    // AMDA §2.3 system fence boundary: a BAR0 AllReduce / cross-rank collective dispatch gets SYSTEM acquire and
    // release, its preceding wave releases at system scope, and its next packet acquires at system scope. Plain
    // tokens without any system collective keep the historical header pattern byte-for-byte.
    std::vector<uint8_t> barriers(launches.size()), sysc(launches.size());
    std::vector<uint16_t> acq(launches.size()), rel(launches.size());
    if (use_policy) {
        for (size_t i = 0; i < launches.size(); ++i) {
            barriers[i] = (chain && aql_chain_link(launches, i)) ? 0u : 1u;
            sysc[i] = launches[i].system_collective || (tuning && launches[i].bar0_collective);
        }
        assign_aql_batch_fences(launches.size(), barriers.data(), sysc.data(), false, acq.data(), rel.data());
    }
    for (size_t i = 0; i < launches.size(); ++i) {
        AqlDispatchPacket* pkt = ring + ((q.next_write_idx + i) % q.ring_packets);
        if (use_policy)
            aql_publish_header(&pkt->header, make_aql_header(kPacketTypeKernelDispatch, barriers[i] != 0u, acq[i], rel[i]));
        else
            aql_publish_header(&pkt->header, make_aql_header(kPacketTypeKernelDispatch, !(chain && aql_chain_link(launches, i)),
                                                             i == 0 ? kFenceScopeSystem : kFenceScopeAgent, kFenceScopeAgent));
    }
    aql_publish_header(reinterpret_cast<uint16_t*>(ring + ((q.next_write_idx + launches.size()) % q.ring_packets)),
                       make_aql_header(kPacketTypeBarrierAnd, true, kFenceScopeSystem, kFenceScopeSystem));
    q.next_write_idx += need;
    return aql_publish_packets(q);  // one write-pointer store, one doorbell
}

}  // namespace vegajet::kfd
