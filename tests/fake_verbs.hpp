// SPDX-License-Identifier: AGPL-3.0-only
// In-process verbs backend for the VJ-401 transport tests: no NIC, no rdma-core, but the same
// interface the dlopen'ed libibverbs backend implements, so the conformance suite exercises the
// real transport code (QP state machine, MR cache, SEND/RECV rings, RDMA WRITE) and only the
// wire is simulated. Delivery reuses the VJ-311 LinkModel (latency + token-bucket pacing), which
// is what lets the same suite assert backpressure and a 10GbE hop.
#pragma once

#include "core/transport/tcp_transport.hpp"
#include "core/transport/verbs.hpp"

#include <atomic>
#include <cstdio>
#include <functional>
#include <condition_variable>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace vjfake {

struct FakeOptions {
    std::string name = "fake_roce0";
    uint32_t active_mtu = 1024;
    uint8_t link_layer = 2; // Ethernet
    uint32_t gid_count = 2;
    vegajet::transport::pp::LinkModel link;
    bool no_devices = false;
    bool ib_link_layer = false; // an InfiniBand port: no RoCEv2 GID
    bool v1_only = false;       // Ethernet port whose GID table has no RoCEv2 entry
    int cq_drain_batch = 16;
};

class FakeVerbs final : public vegajet::transport::roce::Verbs {
  public:
    using Gid = vegajet::transport::roce::Gid;

    using Options = FakeOptions;

    explicit FakeVerbs(Options opts = Options{}) : opts_(std::move(opts)) {
        pump_ = std::thread([this] { pump_loop(); });
    }
    ~FakeVerbs() override {
        quit_ = true;
        wake_.notify_all();
        if (pump_.joinable()) pump_.join();
    }
    FakeVerbs(const FakeVerbs&) = delete;
    FakeVerbs& operator=(const FakeVerbs&) = delete;

    const char* name() const override { return "fake"; }

    // -- introspection for the tests -----------------------------------------------------------
    struct Snapshot {
        uint64_t registrations = 0, deregistrations = 0, sends = 0, writes = 0, rnr = 0, deliveries = 0;
        std::vector<std::string> qp_trace;
        std::string peer_gid;
        uint32_t peer_qpn = 0, peer_mtu = 0;
    };
    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lk(mu_);
        Snapshot s;
        s.registrations = registrations_;
        s.deregistrations = deregistrations_;
        s.sends = sends_;
        s.writes = writes_;
        s.rnr = rnr_;
        s.deliveries = deliveries_;
        s.qp_trace = trace_;
        s.peer_gid = peer_gid_;
        s.peer_qpn = peer_qpn_;
        s.peer_mtu = peer_mtu_;
        return s;
    }

    // -- Verbs ---------------------------------------------------------------------------------
    std::vector<std::string> list_devices(std::string* err) override {
        if (opts_.no_devices) {
            *err = "no RDMA device present";
            return {};
        }
        return {opts_.name};
    }

    bool query_device(const std::string& device, vegajet::transport::roce::DeviceInfo* out, std::string* err) override {
        if (opts_.no_devices || device != opts_.name) {
            *err = "no RDMA device named " + device;
            return false;
        }
        out->name = device;
        out->port_count = 1;
        out->active_port = 1;
        out->active_mtu = opts_.active_mtu;
        out->link_layer = opts_.ib_link_layer ? 1 : opts_.link_layer;
        out->gid_count = opts_.gid_count;
        return true;
    }

    bool open(const std::string& device, int* ctx, std::string* err) override {
        if (opts_.no_devices || device != opts_.name) {
            *err = "no RDMA device named " + device;
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        *ctx = next_handle();
        ctxs_[*ctx] = true;
        return true;
    }

    void close(int ctx) override {
        std::lock_guard<std::mutex> lk(mu_);
        ctxs_.erase(ctx);
    }

    bool query_gid(int ctx, uint8_t port, uint32_t index, Gid* gid, uint32_t* gid_type, std::string* err) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (ctxs_.count(ctx) == 0) {
            *err = "unknown context";
            return false;
        }
        if (port != 1 || index >= opts_.gid_count) {
            *err = "GID index " + std::to_string(index) + " is outside the port table";
            return false;
        }
        *gid = Gid{};
        if (index == 0 && !opts_.v1_only) {
            // Entry 0 is the link-local (RoCEv1) form; entry 1 (below) is the RoCEv2 IPv4-mapped one.
            (*gid)[0] = 0xfe;
            (*gid)[1] = 0x80;
            (*gid)[15] = 0x20;
            *gid_type = 1;
            return true;
        }
        if (opts_.v1_only) {
            *gid_type = 1;
            (*gid)[0] = 0xfe;
            (*gid)[1] = 0x80;
            return true;
        }
        (*gid)[10] = 0xff;
        (*gid)[11] = 0xff;
        (*gid)[12] = 10;
        (*gid)[13] = 0;
        (*gid)[14] = 0;
        (*gid)[15] = 7;
        *gid_type = 2;
        return true;
    }

    bool alloc_pd(int ctx, int* pd, std::string* err) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (ctxs_.count(ctx) == 0) {
            *err = "unknown context";
            return false;
        }
        *pd = next_handle();
        pds_[*pd] = ctx;
        return true;
    }

    void dealloc_pd(int pd) override {
        std::lock_guard<std::mutex> lk(mu_);
        pds_.erase(pd);
    }

    bool create_cq(int ctx, uint32_t depth, int* cq, std::string* err) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (ctxs_.count(ctx) == 0) {
            *err = "unknown context";
            return false;
        }
        (void)depth;
        *cq = next_handle();
        cqs_[*cq] = Cq{};
        return true;
    }

    void destroy_cq(int cq) override {
        std::lock_guard<std::mutex> lk(mu_);
        cqs_.erase(cq);
    }

    bool create_qp(int pd, int cq, const vegajet::transport::roce::QpParams& params, int* qp,
                   std::string* err) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (pds_.count(pd) == 0 || cqs_.count(cq) == 0) {
            *err = "create_qp: unknown pd/cq";
            return false;
        }
        const int handle = next_handle();
        Qp q;
        q.cq = cq;
        q.qpn = 0x40u + static_cast<uint32_t>(handle);
        q.psn = 0x1000u + q.qpn;
        q.recv_capacity = params.recv_wr;
        q.mtu = opts_.active_mtu;
        qps_[handle] = q;
        *qp = handle;
        return true;
    }

    void destroy_qp(int qp) override {
        std::lock_guard<std::mutex> lk(mu_);
        qps_.erase(qp);
    }

    bool modify_qp(int qp, vegajet::transport::roce::QpState to, const vegajet::transport::roce::QpInfo& peer,
                   std::string* err) override {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = qps_.find(qp);
        if (it == qps_.end()) {
            *err = "modify_qp: unknown qp";
            return false;
        }
        Qp& q = it->second;
        using vegajet::transport::roce::QpState;
        const bool legal = (q.state == QpState::Reset && to == QpState::Init) ||
                           (q.state == QpState::Init && to == QpState::Rtr) ||
                           (q.state == QpState::Rtr && to == QpState::Rts) || to == QpState::Reset;
        if (!legal) {
            *err = std::string("illegal QP transition ") + state_name(q.state) + " -> " + state_name(to);
            return false;
        }
        if (to == QpState::Rtr) {
            if (peer.qpn == 0) {
                *err = "modify_qp(RTR): peer QPN is zero";
                return false;
            }
            q.peer_qpn = peer.qpn;
            q.mtu = peer.mtu;
            peer_qpn_ = peer.qpn;
            peer_mtu_ = peer.mtu;
            peer_gid_ = gid_text(peer.gid);
        }
        trace_.push_back(std::string(state_name(q.state)) + "->" + state_name(to));
        q.state = to;
        return true;
    }

    vegajet::transport::roce::QpState qp_state(int qp) const override {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = qps_.find(qp);
        return it == qps_.end() ? vegajet::transport::roce::QpState::Error : it->second.state;
    }

    bool query_qp(int qp, vegajet::transport::roce::QpInfo* out, std::string* err) override {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = qps_.find(qp);
        if (it == qps_.end()) {
            *err = "query_qp: unknown qp";
            return false;
        }
        out->qpn = it->second.qpn;
        out->psn = it->second.psn;
        out->port = 1;
        out->mtu = it->second.mtu == 0 ? opts_.active_mtu : it->second.mtu;
        out->gid = Gid{};
        return true;
    }

    bool reg_mr(int pd, void* address, size_t bytes, vegajet::transport::roce::MrHandle* out, int* mr,
                std::string* err) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (pds_.count(pd) == 0 || address == nullptr || bytes == 0) {
            *err = "reg_mr: invalid pd or range";
            return false;
        }
        const uint32_t key = ++key_;
        Mr m;
        m.addr = reinterpret_cast<uint64_t>(address);
        m.bytes = bytes;
        m.lkey = key;
        m.rkey = key;
        mrs_[key] = m;
        *mr = static_cast<int>(key);
        out->lkey = key;
        out->rkey = key;
        ++registrations_;
        return true;
    }

    // Deregistering an MR leaves its address valid but unowned: a transfer that has not landed yet
    // must not write there (a real HCA fails it, or never even retires it into the peer's memory).
    void dereg_mr(int mr) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (mrs_.erase(static_cast<uint32_t>(mr)) != 0) ++deregistrations_;
    }

    bool post_send(int qp, const vegajet::transport::roce::SendWr& wr, std::string* err) override {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = qps_.find(qp);
        if (it == qps_.end()) {
            *err = "post_send: unknown qp";
            return false;
        }
        using vegajet::transport::roce::WrOp;
        const auto local = mrs_.find(wr.sge.lkey);
        if (local == mrs_.end() || wr.sge.length > local->second.bytes || wr.sge.addr < local->second.addr) {
            *err = "post_send: local SGE is not inside a registered region";
            return false;
        }
        // DMA reads the local buffer at post time: stage the bytes now, like a real HCA.
        std::vector<uint8_t> staged(wr.sge.length);
        if (wr.sge.length != 0) std::memcpy(staged.data(), reinterpret_cast<const void*>(wr.sge.addr), wr.sge.length);
        const auto now = vegajet::transport::pp::Clock::now();
        if (wr.op == WrOp::Send) {
            ++sends_;
            const auto peer = find_by_qpn(it->second.peer_qpn);
            if (peer == qps_.end() || peer->second.state != vegajet::transport::roce::QpState::Rts) {
                complete_local(it->second, Wc{wr.wr_id, 0, false, 9, false});
                return true;
            }
            if (peer->second.rq.empty()) {
                ++rnr_;
                complete_local(it->second, Wc{wr.wr_id, 0, false, 9, false});
                return true;
            }
            const auto recv = peer->second.rq.front();
            peer->second.rq.erase(peer->second.rq.begin());
            if (wr.sge.length > recv.sge.length) {
                complete_local(it->second, Wc{wr.wr_id, 0, false, 1, false});
                return true;
            }
            const auto at = meter_.deliver_at(wr.sge.length, now);
            const int peer_cq = peer->second.cq;
            const uint64_t peer_wr = recv.wr_id;
            const uint64_t dst = recv.sge.addr;
            const uint32_t peer_key = recv.sge.lkey;
            const size_t len = staged.size();
            complete_local(it->second, Wc{wr.wr_id, static_cast<uint32_t>(len), true, 0, false});
            schedule(kCqKey + static_cast<uint64_t>(peer_cq), at,
                     [this, dst, peer_key, staged, len, peer_cq, peer_wr] {
                if (dst != 0 && len != 0) land_local(dst, peer_key, staged.data(), len);
                std::lock_guard<std::mutex> g(mu_);
                auto c = cqs_.find(peer_cq);
                if (c != cqs_.end())
                    c->second.entries.push_back(Wc{peer_wr, static_cast<uint32_t>(len), true, 0, true});
                ++deliveries_;
            });
            return true;
        }
        ++writes_;
        const auto remote = find_by_rkey(wr.rkey);
        if (remote == mrs_.end() || wr.remote_addr < remote->second.addr || wr.sge.length > remote->second.bytes) {
            complete_local(it->second, Wc{wr.wr_id, 0, false, 10, false});
            return true;
        }
        const auto at = meter_.deliver_at(wr.sge.length, now);
        const uint64_t dst = wr.remote_addr;
        const uint32_t rkey = wr.rkey;
        const size_t len = staged.size();
        const int cq = it->second.cq;
        const uint64_t id = wr.wr_id;
        schedule(kCqKey + static_cast<uint64_t>(cq), at, [this, dst, rkey, staged, len, cq, id] {
            if (len != 0) land_local(dst, rkey, staged.data(), len);
            std::lock_guard<std::mutex> g(mu_);
            auto c = cqs_.find(cq);
            if (c != cqs_.end()) c->second.entries.push_back(Wc{id, 0, true, 0, false});
        });
        return true;
    }

    bool post_recv(int qp, const vegajet::transport::roce::RecvWr& wr, std::string* err) override {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = qps_.find(qp);
        if (it == qps_.end()) {
            *err = "post_recv: unknown qp";
            return false;
        }
        if (it->second.rq.size() >= it->second.recv_capacity) {
            *err = "post_recv: receive queue is full";
            return false;
        }
        it->second.rq.push_back(wr);
        return true;
    }

    int poll_cq(int cq, vegajet::transport::roce::Wc* out, int max) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = cqs_.find(cq);
        if (it == cqs_.end()) return -1;
        int n = 0;
        while (n < max && !it->second.entries.empty()) {
            out[n++] = it->second.entries.front();
            it->second.entries.erase(it->second.entries.begin());
        }
        return n;
    }

  private:
    using Wc = vegajet::transport::roce::Wc;
    struct Mr {
        uint64_t addr = 0;
        size_t bytes = 0;
        uint32_t lkey = 0, rkey = 0;
    };
    struct Qp {
        int cq = 0;
        uint32_t qpn = 0, psn = 0, peer_qpn = 0, mtu = 0;
        uint32_t recv_capacity = 0;
        vegajet::transport::roce::QpState state = vegajet::transport::roce::QpState::Reset;
        std::vector<vegajet::transport::roce::RecvWr> rq;
    };
    struct Cq {
        std::vector<Wc> entries;
    };

    static constexpr uint64_t kCqKey = 1ull << 60;

    static const char* state_name(vegajet::transport::roce::QpState s) {
        return vegajet::transport::roce::qp_state_name(s);
    }

    static std::string gid_text(const Gid& g) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%u.%u.%u.%u (raw %02x%02x...)", g[12], g[13], g[14], g[15], g[0], g[1]);
        return buf;
    }

    int next_handle() { return ++handle_; }

    // The DMA lands only while the destination MR is still registered over the whole range. An MR
    // deregistered since the WR was posted means the caller may have freed that region already, so
    // the drop is the honest outcome -- and the driver owns the decision under mu_, not the caller.
    // Takes mu_ itself: the delivery callbacks run unlocked.
    void land_local(uint64_t dst, uint32_t key, const uint8_t* src, size_t len) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto m = mrs_.find(key);
        if (m == mrs_.end() || dst < m->second.addr || len > m->second.addr + m->second.bytes - dst) return;
        std::memcpy(reinterpret_cast<void*>(dst), src, len);
    }

    void complete_local(Qp& q, Wc w) {
        auto c = cqs_.find(q.cq);
        if (c != cqs_.end()) c->second.entries.push_back(w);
    }

    std::map<int, Qp>::iterator find_by_qpn(uint32_t qpn) {
        for (auto it = qps_.begin(); it != qps_.end(); ++it)
            if (it->second.qpn == qpn) return it;
        return qps_.end();
    }
    std::map<uint32_t, Mr>::iterator find_by_rkey(uint32_t rkey) { return mrs_.find(rkey); }

    void schedule(uint64_t key, vegajet::transport::pp::Clock::time_point at, std::function<void()> fn) {
        sched_[key].push_back({at, std::move(fn)});
        wake_.notify_all();
    }

    void pump_loop() {
        using vegajet::transport::pp::Clock;
        std::unique_lock<std::mutex> lk(mu_);
        while (!quit_) {
            const auto now = Clock::now();
            // Fire at most one due callback per scan: the callback runs unlocked, and other threads
            // may change sched_ meanwhile, so no iterator survives it. Rescan from the start after.
            std::function<void()> due;
            for (auto it = sched_.begin(); it != sched_.end() && !due;) {
                auto& list = it->second;
                for (auto f = list.begin(); f != list.end(); ++f) {
                    if (f->at <= now) {
                        due = std::move(f->fn);
                        list.erase(f);
                        break;
                    }
                }
                it = list.empty() ? sched_.erase(it) : std::next(it);
            }
            if (due) {
                lk.unlock();
                due();
                lk.lock();
                continue;
            }
            Clock::time_point next = now + std::chrono::milliseconds(1);
            for (const auto& kv : sched_)
                for (const auto& f : kv.second)
                    next = std::min(next, f.at);
            wake_.wait_until(lk, next);
        }
    }

    struct Due {
        vegajet::transport::pp::Clock::time_point at;
        std::function<void()> fn;
    };

    Options opts_;
    mutable std::mutex mu_;
    std::condition_variable wake_;
    std::atomic<bool> quit_{false};
    std::thread pump_;
    vegajet::transport::pp::LinkMeter meter_{opts_.link};

    int handle_ = 0;
    uint32_t key_ = 0;
    std::map<int, bool> ctxs_;
    std::map<int, int> pds_;
    std::map<int, Cq> cqs_;
    std::map<int, Qp> qps_;
    std::map<uint32_t, Mr> mrs_;
    std::map<uint64_t, std::vector<Due>> sched_;

    uint64_t registrations_ = 0, deregistrations_ = 0, sends_ = 0, writes_ = 0, rnr_ = 0, deliveries_ = 0;
    std::vector<std::string> trace_;
    std::string peer_gid_;
    uint32_t peer_qpn_ = 0, peer_mtu_ = 0;
};

} // namespace vjfake
