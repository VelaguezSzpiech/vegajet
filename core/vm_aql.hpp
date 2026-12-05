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
};

inline bool aql_submit_token(KfdAqlQueue& q, const std::vector<TokenLaunch>& launches, uint64_t completion_signal_va,
                             std::string* why) {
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
        pkt->setup = 1;  // one dimension
        pkt->workgroup_size_x = l.workgroup_x;
        pkt->workgroup_size_y = 1;
        pkt->workgroup_size_z = 1;
        pkt->reserved0 = 0;
        pkt->grid_size_x = l.grid_x;
        pkt->grid_size_y = 1;
        pkt->grid_size_z = 1;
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
    for (size_t i = 0; i < launches.size(); ++i) {
        AqlDispatchPacket* pkt = ring + ((q.next_write_idx + i) % q.ring_packets);
        aql_publish_header(&pkt->header, make_aql_header(kPacketTypeKernelDispatch, true,
                                                         i == 0 ? kFenceScopeSystem : kFenceScopeAgent, kFenceScopeAgent));
    }
    aql_publish_header(reinterpret_cast<uint16_t*>(ring + ((q.next_write_idx + launches.size()) % q.ring_packets)),
                       make_aql_header(kPacketTypeBarrierAnd, true, kFenceScopeSystem, kFenceScopeSystem));
    q.next_write_idx += need;
    return aql_publish_packets(q);  // one write-pointer store, one doorbell
}

}  // namespace vegajet::kfd
