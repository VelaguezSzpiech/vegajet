// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
namespace vegajet::ds41_iq1m {
// Single queue owner. Intermediate rings do NOT arm the queue signal.
// Publish the final barrier on each rank before waiting for any rank.
class FfnFence {
    enum class Phase { idle, open, download, armed, failed } p=Phase::idle;
  public:
    bool begin() {
        if (p!=Phase::idle) return false;
        p=Phase::open;
        return true;
    }
    bool download() {
        if (p!=Phase::open) return false;
        p=Phase::download;
        return true;
    }
    template<class Queue> bool submit(Queue& q,unsigned r) {
        if (p==Phase::open) { q.ring_doorbell(r); return true; }
        if (p!=Phase::download) return false;
        p=q.submit_batch(r)?Phase::armed:Phase::failed;
        return p==Phase::armed;
    }
    template<class Queue> bool read(Queue& q,unsigned r) {
        if (p!=Phase::armed) return false;
        p=q.wait_idle(r)?Phase::idle:Phase::failed;
        return p==Phase::idle;
    }
    template<class Queue> bool drain(Queue& q,unsigned r) {
        if (p==Phase::idle) return q.wait_idle(r);
        // A failed cold lease or packet build may follow a doorbell without
        // a signal. Fence all valid packets before returning the leases.
        if (p==Phase::open) p=Phase::download;
        if (p==Phase::download && !submit(q,r)) return false;
        return read(q,r);
    }
};
} // namespace vegajet::ds41_iq1m
