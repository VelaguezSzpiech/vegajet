// SPDX-License-Identifier: AGPL-3.0-only
// VJ-401 two-node allreduce bench: one RDMA WRITE per rank per step into the peer's registered
// slot, local sum, CQ completion polled through the transport ticket. This is the job the rig
// runs with real NICs (`ops/rig_jobs/VJ-401.sh`, gate < 6 us per 4 KiB allreduce); `--fake` runs
// both ranks in one process over the fake verbs backend, which proves the collective and the
// plumbing on a CPU-only box but is NOT the hardware number.
//
// Usage:
//   vj_roce_ar_bench --listen --port 18515 [--device mlx5_0] [--mtu 1024] [--bytes 4096]
//   vj_roce_ar_bench --peer 10.0.0.2:18515 [...]
//   vj_roce_ar_bench --fake [--bytes 4096] [--iters 2000]
//
// Protocol (2 ranks, ring not needed at this size): each rank owns a slot of
// [u64 step tag][payload]; per step it RDMA-WRITEs the whole slot into the peer's slot, waits for
// its own completion, then spins on the peer's step tag before reducing locally.
#include "core/transport/roce_transport.hpp"
#include "tests/fake_verbs.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace pp = vegajet::transport::pp;
namespace roce = vegajet::transport::roce;

namespace {

struct Options {
    bool listen = false;
    bool fake = false;
    std::string peer_host;
    uint16_t port = 18515;
    std::string device;
    uint32_t mtu = 1024;
    uint32_t bytes = 4096;
    uint32_t iters = 2000;
    uint32_t warmup = 50;
};

// Per-rank buffer. A ring of kSlots receive slots plus a separate send area, so a rank never
// overwrites data the peer is still reading; the peer's `freed` word releases a slot once it has
// consumed it. Tags are compared monotonically (>=), so a rank that runs a step ahead can never
// make the other rank miss its arrival proof.
//   [0]                       freed word: highest step tag the peer consumed from this slot ring
//   [1 + i*(1+p) + 0]         slot i tag
//   [1 + i*(1+p) + 1 .. +p]   slot i payload
//   [1 + S*(1+p) .. +p]       send payload (this rank's data)
//   [last]                    outgoing tag
struct Slot {
    static constexpr size_t kSlots = 4;
    std::vector<uint64_t> words;
    size_t payload_words = 0;

    void init(uint32_t bytes) {
        payload_words = (static_cast<size_t>(bytes) + sizeof(uint64_t) - 1) / sizeof(uint64_t);
        words.assign(1 + kSlots * (1 + payload_words) + payload_words + 1, 0);
    }
    uint64_t* freed() { return words.data(); }
    uint64_t* tag(size_t i) { return words.data() + 1 + i * (1 + payload_words); }
    float* recv(size_t i) { return reinterpret_cast<float*>(tag(i) + 1); }
    float* send() { return reinterpret_cast<float*>(words.data() + 1 + kSlots * (1 + payload_words)); }
    uint64_t* outgoing() { return words.data() + words.size() - 1; }
    size_t count() const { return payload_words * sizeof(uint64_t) / sizeof(float); }
    uint64_t bytes() const { return words.size() * sizeof(uint64_t); }
    uint64_t payload_bytes() const { return payload_words * sizeof(uint64_t); }
    uint64_t tag_offset(size_t i) const { return (1 + i * (1 + payload_words)) * sizeof(uint64_t); }
    uint64_t recv_offset(size_t i) const { return (2 + i * (1 + payload_words)) * sizeof(uint64_t); }
    uint64_t send_offset() const { return (1 + kSlots * (1 + payload_words)) * sizeof(uint64_t); }
    uint64_t outgoing_offset() const { return (words.size() - 1) * sizeof(uint64_t); }
};

void fill(Slot& s, float value) {
    for (size_t i = 0; i < s.count(); ++i)
        s.send()[i] = value;
}

bool spin_at_least(uint64_t* word, uint64_t want, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (__atomic_load_n(word, __ATOMIC_ACQUIRE) >= want) return true;
        std::this_thread::yield();
    }
    return false;
}

double percentile(std::vector<double>& v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t i = std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size() - 1)));
    return v[i];
}

int run_rank(pp::RoceTransport& t, Slot& slot, const Options& o, bool is_rank0) {
    const float kMine = is_rank0 ? 1.0f : 2.0f; // rank 0 -> 1.0, rank 1 -> 2.0
    const uint64_t pb = slot.payload_bytes();
    std::vector<double> samples;
    samples.reserve(o.iters);
    for (uint32_t step = 0; step < o.iters + o.warmup; ++step) {
        const uint64_t tag = static_cast<uint64_t>(step) + 1;
        const size_t i = step % Slot::kSlots;
        // Reusing a receive slot is only safe once the peer consumed the step that used it.
        if (step >= Slot::kSlots && !spin_at_least(slot.freed(), tag - Slot::kSlots, 5000)) {
            std::fprintf(stderr, "peer did not free slot %zu (step %u)\n", i, step);
            return 1;
        }
        fill(slot, kMine);
        const auto t0 = std::chrono::steady_clock::now();
        // Payload into the peer's slot, then the tag. Same queue pair, so the tag is only visible
        // after the payload: one one-way exchange, no ACK from the receiving CPU.
        auto sub =
            t.write_remote(/*remote handle*/ 0x1, slot.recv_offset(i), /*local handle*/ 0x1, slot.send_offset(), pb);
        if (sub.error) {
            std::fprintf(stderr, "write_remote(payload): %s\n", sub.error.message.c_str());
            return 1;
        }
        if (t.wait(sub.ticket, std::chrono::seconds(5)).completion != vegajet::transport::Completion::Complete) {
            std::fprintf(stderr, "payload completion failed at step %u\n", step);
            return 1;
        }
        __atomic_store_n(slot.outgoing(), tag, __ATOMIC_RELEASE);
        sub = t.write_remote(/*remote handle*/ 0x1, slot.tag_offset(i), /*local handle*/ 0x1, slot.outgoing_offset(),
                             sizeof(uint64_t));
        if (sub.error) {
            std::fprintf(stderr, "write_remote(tag): %s\n", sub.error.message.c_str());
            return 1;
        }
        if (t.wait(sub.ticket, std::chrono::seconds(5)).completion != vegajet::transport::Completion::Complete) {
            std::fprintf(stderr, "tag completion failed at step %u\n", step);
            return 1;
        }
        if (!spin_at_least(slot.tag(i), tag, 5000)) {
            std::fprintf(stderr, "peer did not deliver step %u\n", step);
            return 1;
        }
        // The allreduce result: our own send half plus the peer's data in the receive slot.
        const float want = 1.0f + 2.0f;
        for (size_t j = 0; j < slot.count(); ++j) {
            const float sum = slot.send()[j] + slot.recv(i)[j];
            if (sum != want) {
                std::fprintf(stderr, "allreduce mismatch at step %u: %f != %f\n", step, sum, want);
                return 1;
            }
        }
        if (step >= o.warmup) {
            const double us = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                      std::chrono::steady_clock::now() - t0)
                                                      .count()) /
                              1000.0;
            samples.push_back(us);
        }
        // Release the slot: the peer may reuse it after kSlots more steps.
        __atomic_store_n(slot.freed(), tag, __ATOMIC_RELEASE);
        sub = t.write_remote(/*remote handle*/ 0x1, 0, /*local handle*/ 0x1, 0, sizeof(uint64_t));
        if (sub.error ||
            t.wait(sub.ticket, std::chrono::seconds(5)).completion != vegajet::transport::Completion::Complete) {
            std::fprintf(stderr, "freed write failed at step %u\n", step);
            return 1;
        }
    }
    double sum = 0;
    for (double x : samples)
        sum += x;
    const double avg = samples.empty() ? 0.0 : sum / static_cast<double>(samples.size());
    std::printf("VJ401_AR ranks=2 bytes=%u iters=%zu avg_us=%.3f p50_us=%.3f p99_us=%.3f min_us=%.3f\n", o.bytes,
                samples.size(), avg, percentile(samples, 0.50), percentile(samples, 0.99), percentile(samples, 0.0));
    std::printf("PASS 2-node allreduce over RDMA WRITE\n");
    return 0;
}

int run_fake(const Options& o) {
    vjfake::FakeVerbs::Options fopts;
    fopts.active_mtu = o.mtu;
    fopts.link.enabled = false; // measure the plumbing, not an emulated wire
    auto verbs = std::make_shared<vjfake::FakeVerbs>(fopts);
    pp::RoceConfig ca;
    ca.role = pp::Role::Listen;
    ca.device = fopts.name;
    ca.mtu = o.mtu;
    ca.max_frame_bytes = 64 * 1024;
    ca.qp_depth = 16;
    ca.ring_frames = 8;
    ca.verbs = verbs;
    pp::RoceTransport a(ca);
    Slot sa, sb;
    sa.init(o.bytes);
    sb.init(o.bytes);
    if (a.register_buffer(0x1, sa.words.data(), sa.bytes(), vegajet::transport::DType::F32))
        return std::fprintf(stderr, "register a\n"), 1;
    vegajet::status::Error ea;
    std::thread ta([&] { ea = a.start(); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (a.local_port() == 0 && !ea && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    if (ea) {
        ta.join();
        std::fprintf(stderr, "rank0 start: %s\n", ea.message.c_str());
        return 1;
    }
    pp::RoceConfig cb = ca;
    cb.role = pp::Role::Connect;
    cb.port = a.local_port();
    pp::RoceTransport b(cb);
    if (b.register_buffer(0x1, sb.words.data(), sb.bytes(), vegajet::transport::DType::F32))
        return std::fprintf(stderr, "register b\n"), 1;
    vegajet::status::Error eb;
    std::thread tb([&] { eb = b.start(); });
    ta.join();
    tb.join();
    if (eb) {
        std::fprintf(stderr, "rank1 start: %s\n", eb.message.c_str());
        return 1;
    }
    int rc0 = 0, rc1 = 0;
    std::thread r0([&] { rc0 = run_rank(a, sa, o, true); });
    std::thread r1([&] { rc1 = run_rank(b, sb, o, false); });
    r0.join();
    r1.join();
    std::fprintf(stderr, "NOTE --fake: in-process plumbing only; the < 6 us gate needs the rig (hw:roce-nics)\n");
    return rc0 == 0 && rc1 == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--listen") {
            o.listen = true;
        } else if (a == "--fake") {
            o.fake = true;
        } else if (a == "--peer") {
            const std::string v = next("--peer");
            const auto colon = v.rfind(':');
            if (colon == std::string::npos) {
                std::fprintf(stderr, "--peer wants HOST:PORT\n");
                return 2;
            }
            o.peer_host = v.substr(0, colon);
            o.port = static_cast<uint16_t>(std::atoi(v.c_str() + colon + 1));
        } else if (a == "--port") {
            o.port = static_cast<uint16_t>(std::atoi(next("--port")));
        } else if (a == "--device") {
            o.device = next("--device");
        } else if (a == "--mtu") {
            o.mtu = static_cast<uint32_t>(std::atoi(next("--mtu")));
        } else if (a == "--bytes") {
            o.bytes = static_cast<uint32_t>(std::atoi(next("--bytes")));
        } else if (a == "--iters") {
            o.iters = static_cast<uint32_t>(std::atoi(next("--iters")));
        } else if (a == "--warmup") {
            o.warmup = static_cast<uint32_t>(std::atoi(next("--warmup")));
        } else if (a == "--help" || a == "-h") {
            std::printf("usage: %s (--listen --port N | --peer HOST:PORT | --fake) [--device D] [--bytes N]\n",
                        argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (o.bytes < sizeof(float) || o.bytes % sizeof(float) != 0) {
        std::fprintf(stderr, "--bytes must be a positive multiple of 4\n");
        return 2;
    }
    if (o.fake) return run_fake(o);
    if (!o.listen && o.peer_host.empty()) {
        std::fprintf(stderr, "choose --listen or --peer HOST:PORT (or --fake for the CPU proof)\n");
        return 2;
    }

    pp::RoceConfig cfg;
    cfg.role = o.listen ? pp::Role::Listen : pp::Role::Connect;
    cfg.host = "0.0.0.0";
    cfg.port = o.port;
    cfg.device = o.device;
    cfg.mtu = o.mtu;
    cfg.max_frame_bytes = 64 * 1024;
    cfg.qp_depth = 16;
    cfg.ring_frames = 8;
    cfg.connect_timeout_ms = 20000;
    if (!o.listen) cfg.host = o.peer_host;
    pp::RoceTransport t(cfg);
    Slot mine;
    mine.init(o.bytes);
    if (t.register_buffer(0x1, mine.words.data(), mine.bytes(), vegajet::transport::DType::F32)) {
        std::fprintf(stderr, "register_buffer failed\n");
        return 1;
    }
    // The peer's slot is a different buffer on the other host; it arrives through the hello table,
    // so the bench only needs its handle. Both ranks use 0x1 for their own slot.
    const auto err = t.start();
    if (err) {
        std::fprintf(stderr, "start: %s\n", err.message.c_str());
        return 1;
    }
    std::fprintf(stderr, "device=%s gid=%s qpn=%u peer_qpn=%u mtu=%u\n", t.roce_stats().device.c_str(),
                 t.roce_stats().gid.c_str(), t.roce_stats().qpn, t.roce_stats().peer_qpn, t.roce_stats().mtu);
    return run_rank(t, mine, o, o.listen);
}
