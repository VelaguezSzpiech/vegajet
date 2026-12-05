// SPDX-License-Identifier: AGPL-3.0-only
// core/vm_aql.hpp single-submit token ring, CPU only: the ring, write pointer and doorbell are host memory.
//   * a 98-launch token (qwen4exp's plan) becomes 98 barrier-bit dispatch packets + 1 BARRIER_AND carrying the signal;
//   * first packet acquires at system scope, the rest at agent scope; only the barrier packet has system release;
//   * one doorbell store per token, value = last packet index; consecutive tokens wrap the ring correctly;
//   * a token that does not fit is refused with nothing written and no doorbell.
#include "core/vm_aql.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace vegajet::kfd;

namespace {
int failures = 0;
void check(bool ok, const std::string& w) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", w.c_str());
    }
}
uint16_t type_of(uint16_t h) { return h & 0xff; }
bool barrier_of(uint16_t h) { return (h >> 8) & 1; }
uint16_t acq_of(uint16_t h) { return (h >> 9) & 3; }
uint16_t rel_of(uint16_t h) { return (h >> 11) & 3; }
}  // namespace

int main() {
    std::vector<AqlDispatchPacket> ring(256);
    for (auto& p : ring) p.header = kPacketTypeInvalid;
    volatile uint64_t wptr = 0, rptr = 0, doorbell = ~0ull;
    KfdAqlQueue q;
    q.ring_packets = 256;
    q.ring_buf.host_ptr = ring.data();
    q.write_ptr = &wptr;
    q.read_ptr = &rptr;
    q.doorbell = &doorbell;
    std::vector<TokenLaunch> tok(98);
    for (size_t i = 0; i < tok.size(); ++i) tok[i] = {0x1000 + i * 64, 0x9000 + i * 64, 240 * 256, 256, 0};
    std::string why;
    check(aql_submit_token(q, tok, 0xabc0, &why), "token 1 submits: " + why);
    check(wptr == 99 && doorbell == 98 && q.next_write_idx == 99, "one write-pointer store and one doorbell for 99 packets");
    bool ok = true;
    for (size_t i = 0; i < 98; ++i) {
        const uint16_t h = ring[i].header;
        ok = ok && type_of(h) == kPacketTypeKernelDispatch && barrier_of(h) && rel_of(h) == kFenceScopeAgent &&
             acq_of(h) == (i == 0 ? kFenceScopeSystem : kFenceScopeAgent) && ring[i].completion_signal == 0 &&
             ring[i].kernel_object == 0x1000 + i * 64 && ring[i].kernarg_address == 0x9000 + i * 64 &&
             ring[i].private_segment_size == 0 && ring[i].grid_size_x == 240 * 256;
    }
    check(ok, "98 in-order barrier dispatches, system acquire only on the first, no per-launch signal");
    const uint16_t bh = ring[98].header;
    const auto* raw = reinterpret_cast<const uint64_t*>(&ring[98]);
    check(type_of(bh) == kPacketTypeBarrierAnd && acq_of(bh) == kFenceScopeSystem && rel_of(bh) == kFenceScopeSystem &&
              raw[7] == 0xabc0,
          "the trailing BARRIER_AND carries the only completion signal, system scope");
    // ring room: the CP consumed nothing, so a second 98-launch token does not fit (99 + 99 <= 256, a third would not)
    check(aql_submit_token(q, tok, 0xabc0, &why), "token 2 fits (198 of 256)");
    const uint64_t db = doorbell;
    check(!aql_submit_token(q, tok, 0xabc0, &why) && doorbell == db && q.next_write_idx == 198 &&
              ring[198 % 256].header == kPacketTypeInvalid,
          "token 3 is refused untouched while the CP has not consumed: " + why);
    rptr = 198;  // CP drained both tokens
    check(aql_submit_token(q, tok, 0xabc0, &why) && doorbell == 296 && type_of(ring[(198 + 98) % 256].header) == kPacketTypeBarrierAnd,
          "after the CP drains, token 3 wraps the ring");
    if (failures) {
        std::printf("test_vm_aql: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_vm_aql: all checks passed\n");
    return 0;
}
