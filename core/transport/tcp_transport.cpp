// SPDX-License-Identifier: AGPL-3.0-only
#include "core/transport/tcp_transport.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>

namespace vegajet::transport::pp {
namespace {
using status::ErrorCode;

inline bool dtype_valid(DType d) { return static_cast<uint32_t>(d) <= static_cast<uint32_t>(DType::U32); }

void put16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
}
void put32(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}
void put64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}
uint16_t rd16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
uint32_t rd32(const uint8_t* p) {
    uint32_t v = 0;
    for (int i = 3; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}
uint64_t rd64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}
void push32(std::vector<uint8_t>& b, uint32_t v) {
    const size_t at = b.size();
    b.resize(at + 4);
    put32(b.data() + at, v);
}
void push64(std::vector<uint8_t>& b, uint64_t v) {
    const size_t at = b.size();
    b.resize(at + 8);
    put64(b.data() + at, v);
}
uint32_t crc_extend(uint32_t crc, const uint8_t* p, size_t n) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (c >> 1) ^ 0x82F63B78u : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xffu] ^ (crc >> 8);
    return ~crc;
}

struct Reg {
    void* ptr = nullptr;
    uint64_t bytes = 0;
    DType dtype = DType::U8;
};

// Unique issuer per instance; zero is invalid, so tickets from another instance never match.
uint64_t next_issuer() {
    static std::atomic<uint64_t> counter{0};
    return ++counter;
}

std::string errno_text(const char* what) { return std::string(what) + ": " + std::strerror(errno); }

// Contract Copy validation shared by both link implementations: dtype equality, host buffers,
// registered handles, extent overflow and same-buffer overlap. `remote` selects the destination
// table (this endpoint's registrations or the peer's).
struct CopyPlan {
    const Reg* src = nullptr;
    const Reg* dst = nullptr;
};

status::Error check_copy(const Copy& c, bool remote, const std::map<uint64_t, Reg>& local,
                         const std::map<uint64_t, Reg>& peer, CopyPlan& out) {
    using status::ErrorCode;
    if (c.bytes == 0) return {ErrorCode::InvalidInput, "zero-byte copy"};
    if (c.source.dtype != c.destination.dtype)
        return {ErrorCode::InvalidInput, "source/destination dtype mismatch"};
    if (c.kind != CopyKind::H2H && c.kind != CopyKind::Peer)
        return {ErrorCode::Unsupported, "host buffers only: H2H or Peer"};
    if (c.source.device_index != host_device || c.destination.device_index != host_device)
        return {ErrorCode::Unsupported, "host buffers only"};
    if (c.source.address_kind != AddressKind::RegisteredHandle ||
        c.destination.address_kind != AddressKind::RegisteredHandle)
        return {ErrorCode::InvalidInput, "registered handles only"};
    const auto src = local.find(c.source.address);
    if (src == local.end()) return {ErrorCode::InvalidInput, "source handle is not registered"};
    if (c.source_offset_bytes > src->second.bytes || c.bytes > src->second.bytes - c.source_offset_bytes)
        return {ErrorCode::InvalidInput, "source range exceeds the registration"};
    if (src->second.dtype != c.source.dtype)
        return {ErrorCode::InvalidInput, "source registration dtype mismatch"};
    const auto& table = remote ? peer : local;
    const auto dst = table.find(c.destination.address);
    if (dst == table.end())
        return {ErrorCode::InvalidInput,
                remote ? "destination handle is not registered on the peer" : "destination handle is not registered"};
    if (c.destination_offset_bytes > dst->second.bytes ||
        c.bytes > dst->second.bytes - c.destination_offset_bytes)
        return {ErrorCode::InvalidInput, "destination range exceeds the registration"};
    if (dst->second.dtype != c.destination.dtype)
        return {ErrorCode::InvalidInput, "destination registration dtype mismatch"};
    if (!remote && c.source.address == c.destination.address) {
        const uint64_t s0 = c.source_offset_bytes, s1 = s0 + c.bytes;
        const uint64_t d0 = c.destination_offset_bytes, d1 = d0 + c.bytes;
        if (s0 < d1 && d0 < s1) return {ErrorCode::InvalidInput, "overlapping copy ranges"};
    }
    out.src = &src->second;
    out.dst = &dst->second;
    return {};
}

int set_nonblocking(int fd) {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) return -1;
    return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

// One-way deadline in nanoseconds from now, clamped to [0, idle_ns].
int64_t ns_until(Clock::time_point at, Clock::time_point now, int64_t idle_ns) {
    if (at == Clock::time_point::max()) return idle_ns;
    const int64_t d = std::chrono::duration_cast<std::chrono::nanoseconds>(at - now).count();
    return std::max<int64_t>(0, std::min(d, idle_ns));
}
} // namespace

const char* frame_kind_name(FrameKind k) {
    switch (k) {
    case FrameKind::Hidden: return "hidden";
    case FrameKind::Logits: return "logits";
    case FrameKind::Control: return "control";
    case FrameKind::Heartbeat: return "heartbeat";
    case FrameKind::Ack: return "ack";
    case FrameKind::Nack: return "nack";
    case FrameKind::Tensor: return "tensor";
    }
    return "unknown";
}

uint32_t crc32c(const void* data, size_t bytes) {
    return crc_extend(0, static_cast<const uint8_t*>(data), bytes);
}

std::vector<uint8_t> encode_frame(const Frame& f) {
    const uint64_t n = f.payload.size();
    std::vector<uint8_t> out(kFrameHeaderBytes + n);
    uint8_t* h = out.data();
    put32(h + 0, kFrameMagic);
    put16(h + 4, kFrameVersion);
    put16(h + 6, static_cast<uint16_t>(f.kind));
    put32(h + 8, f.stage);
    put32(h + 12, f.epoch);
    put32(h + 16, f.seq);
    put32(h + 20, static_cast<uint32_t>(f.dtype));
    put32(h + 24, f.flags);
    put32(h + 28, 0); // crc placeholder
    put64(h + 32, n);
    put64(h + 40, f.tensor_id);
    put64(h + 48, f.step);
    put64(h + 56, f.token_index);
    if (n) std::memcpy(h + kFrameHeaderBytes, f.payload.data(), n);
    uint32_t crc = crc_extend(0, h, kFrameHeaderBytes);
    if (n) crc = crc_extend(crc, h + kFrameHeaderBytes, n);
    put32(h + 28, crc);
    return out;
}

Parse parse_frame(const uint8_t* data, size_t bytes, Frame& out, size_t& consumed, status::Error& err) {
    consumed = 0;
    if (bytes < kFrameHeaderBytes) return Parse::Incomplete;
    if (rd32(data + 0) != kFrameMagic) {
        err = {ErrorCode::InvalidInput, "frame magic is not VJPP"};
        return Parse::Error;
    }
    const uint16_t version = rd16(data + 4);
    if (version != kFrameVersion) {
        err = {ErrorCode::Unsupported, "unsupported frame version " + std::to_string(version)};
        return Parse::Error;
    }
    const uint32_t kind = rd16(data + 6);
    if (kind > static_cast<uint32_t>(FrameKind::Tensor)) {
        err = {ErrorCode::InvalidInput, "unknown frame kind " + std::to_string(kind)};
        return Parse::Error;
    }
    const uint32_t dtype = rd32(data + 20);
    if (!dtype_valid(static_cast<DType>(dtype))) {
        err = {ErrorCode::InvalidInput, "unknown frame dtype " + std::to_string(dtype)};
        return Parse::Error;
    }
    const uint64_t n = rd64(data + 32);
    if (n > kMaxFrameBytes) {
        err = {ErrorCode::InvalidInput, "frame payload " + std::to_string(n) + " B exceeds the 16 MiB cap"};
        return Parse::Error;
    }
    if (bytes - kFrameHeaderBytes < n) return Parse::Incomplete;
    uint8_t hdr[kFrameHeaderBytes];
    std::memcpy(hdr, data, kFrameHeaderBytes);
    const uint32_t want = rd32(hdr + 28);
    put32(hdr + 28, 0);
    uint32_t crc = crc_extend(0, hdr, kFrameHeaderBytes);
    if (n) crc = crc_extend(crc, data + kFrameHeaderBytes, static_cast<size_t>(n));
    if (crc != want) {
        err = {ErrorCode::ExecutionFailed, "frame CRC mismatch"};
        return Parse::Error;
    }
    out.kind = static_cast<FrameKind>(kind);
    out.dtype = static_cast<DType>(dtype);
    out.stage = rd32(data + 8);
    out.epoch = rd32(data + 12);
    out.seq = rd32(data + 16);
    out.flags = rd32(data + 24);
    out.tensor_id = rd64(data + 40);
    out.step = rd64(data + 48);
    out.token_index = rd64(data + 56);
    out.payload.resize(static_cast<size_t>(n));
    if (n) std::memcpy(out.payload.data(), data + kFrameHeaderBytes, static_cast<size_t>(n));
    consumed = kFrameHeaderBytes + static_cast<size_t>(n);
    return Parse::Ok;
}

double wire_us(const LinkModel& m, uint64_t bytes) {
    if (!m.enabled) return 0.0;
    const double rate = m.bandwidth_gbit_s * 0.125; // bytes per ns (1 Gbit/s = 0.125 B/ns)
    double ser_ns = 0.0;
    if (rate > 0.0 && bytes > m.burst_bytes) ser_ns = static_cast<double>(bytes - m.burst_bytes) / rate;
    return std::max(0.0, m.latency_us) + ser_ns / 1000.0;
}

LinkMeter::LinkMeter(LinkModel model) : model_(model) {
    if (model_.bandwidth_gbit_s < 0.0) model_.bandwidth_gbit_s = 0.0;
    rate_per_ns_ = model_.enabled ? model_.bandwidth_gbit_s * 0.125 : 0.0;
    tokens_ = static_cast<double>(model_.burst_bytes);
    last_ = Clock::now();
    busy_until_ = last_;
}

Clock::time_point LinkMeter::deliver_at(uint64_t bytes, Clock::time_point now) {
    if (!model_.enabled) return now;
    const auto t = std::max(now, last_);
    if (rate_per_ns_ > 0.0) {
        const double elapsed = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t - last_).count());
        tokens_ = std::min(static_cast<double>(model_.burst_bytes), tokens_ + elapsed * rate_per_ns_);
    }
    double ser_ns = 0.0;
    if (rate_per_ns_ > 0.0) {
        const double need = static_cast<double>(bytes) - tokens_;
        if (need > 0.0) {
            ser_ns = need / rate_per_ns_;
            tokens_ = 0.0;
        } else {
            tokens_ -= static_cast<double>(bytes);
        }
    }
    last_ = t;
    const auto start = std::max(t, busy_until_);
    const auto ser = std::chrono::nanoseconds(static_cast<int64_t>(ser_ns));
    const auto lat = std::chrono::nanoseconds(static_cast<int64_t>(std::max(0.0, model_.latency_us) * 1000.0));
    busy_until_ = start + ser;
    return busy_until_ + lat;
}

// ---------------------------------------------------------------------------------------------
// TCP endpoint
// ---------------------------------------------------------------------------------------------
struct TcpTransport::Impl {
    struct Slot {
        WaitStatus status;
        Clock::time_point submitted{};
    };
    struct Out {
        std::vector<uint8_t> wire;
        uint32_t seq = 0;
        uint64_t ticket = 0;
        uint64_t payload_bytes = 0;
    };

    explicit Impl(TcpConfig c) : cfg(std::move(c)), meter(cfg.link), issuer(next_issuer()) {}

    TcpConfig cfg;
    LinkMeter meter;
    uint64_t issuer = 0;

    int fd = -1;
    int listen_fd = -1;
    uint16_t bound_port = 0;
    std::thread io;
    std::atomic<bool> stopping{false};
    std::atomic<bool> up{false};
    std::atomic<bool> down{false};

    mutable std::mutex mu;
    std::condition_variable cv;
    std::deque<Frame> inbound;
    struct Pending {
        Frame frame;
        Clock::time_point at{};
    };
    std::deque<Pending> pending;
    std::deque<Out> outq;
    std::vector<uint8_t> txbuf;
    std::vector<uint8_t> rxbuf;
    std::map<uint64_t, Slot> tickets;
    std::map<uint32_t, uint64_t> seq_ticket;
    std::map<uint64_t, Reg> regs;
    std::map<uint64_t, Reg> peer_regs;
    uint32_t seq_out = 0, seq_in = 0;
    uint64_t in_flight = 0;
    uint64_t ticket_seq = 0;
    bool corrupt_next = false;
    LinkStats stats;

    uint64_t new_ticket_locked() { return ++ticket_seq; }

    void queue_raw_locked(const std::vector<uint8_t>& bytes) { txbuf.insert(txbuf.end(), bytes.begin(), bytes.end()); }

    void complete(uint32_t seq, Completion c, status::Error err) {
        std::lock_guard<std::mutex> lk(mu);
        const auto sit = seq_ticket.find(seq);
        if (sit == seq_ticket.end()) return;
        auto& slot = tickets[sit->second];
        if (slot.status.completion != Completion::Pending) return;
        slot.status = {c, std::move(err)};
        if (c == Completion::Complete) {
            const double us = static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - slot.submitted).count()) / 1000.0;
            stats.last_hop_us = us;
            stats.max_hop_us = std::max(stats.max_hop_us, us);
        }
        if (in_flight) --in_flight;
        cv.notify_all();
    }

    void ack_locked(uint32_t seq) {
        Frame a;
        a.kind = FrameKind::Ack;
        a.seq = seq;
        a.stage = cfg.stage;
        a.epoch = cfg.epoch;
        queue_raw_locked(encode_frame(a));
    }
    void nack_locked(uint32_t seq, const std::string& why) {
        Frame a;
        a.kind = FrameKind::Nack;
        a.seq = seq;
        a.stage = cfg.stage;
        a.epoch = cfg.epoch;
        a.payload.assign(why.begin(), why.end());
        queue_raw_locked(encode_frame(a));
        ++stats.nacks;
    }

    void hello_locked() {
        Frame h;
        h.kind = FrameKind::Control;
        h.flags = kFlagHello;
        h.stage = cfg.stage;
        h.epoch = cfg.epoch;
        push32(h.payload, static_cast<uint32_t>(regs.size()));
        for (const auto& [handle, r] : regs) {
            push64(h.payload, handle);
            push64(h.payload, r.bytes);
            push32(h.payload, static_cast<uint32_t>(r.dtype));
        }
        queue_raw_locked(encode_frame(h));
    }

    void on_hello(const Frame& f) {
        std::map<uint64_t, Reg> table;
        size_t at = 0;
        const auto* p = f.payload.data();
        if (f.payload.size() < 4) return;
        const uint32_t n = rd32(p);
        at = 4;
        for (uint32_t i = 0; i < n; ++i) {
            if (at + 20 > f.payload.size()) return;
            const uint64_t handle = rd64(p + at);
            const uint64_t bytes = rd64(p + at + 8);
            const uint32_t dtype = rd32(p + at + 16);
            at += 20;
            table[handle] = Reg{nullptr, bytes, static_cast<DType>(dtype)};
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            peer_regs = std::move(table);
        }
        up = true;
        cv.notify_all();
    }

    // A parsed data frame: order it, then hold it until the emulated wire delivers it.
    void on_data(Frame f) {
        if (f.seq != seq_in + 1) {
            std::lock_guard<std::mutex> lk(mu);
            ++stats.reordered;
        }
        seq_in = f.seq;
        const auto at = meter.deliver_at(f.payload.size() + kFrameHeaderBytes, Clock::now());
        std::lock_guard<std::mutex> lk(mu);
        pending.push_back({std::move(f), at});
        cv.notify_all();
    }

    void on_frame(Frame f) {
        if (f.kind == FrameKind::Ack) {
            complete(f.seq, Completion::Complete, {});
            return;
        }
        if (f.kind == FrameKind::Nack) {
            const std::string why(f.payload.begin(), f.payload.end());
            complete(f.seq, Completion::Failed,
                     {ErrorCode::ExecutionFailed, why.empty() ? "peer rejected the frame" : why});
            return;
        }
        if (f.kind == FrameKind::Control && (f.flags & kFlagHello)) {
            on_hello(f);
            return;
        }
        on_data(std::move(f));
    }

    // Move due frames to the destination and acknowledge them.
    void promote_due() {
        std::vector<Pending> ready;
        {
            std::lock_guard<std::mutex> lk(mu);
            const auto now = Clock::now();
            while (!pending.empty() && pending.front().at <= now) {
                ready.push_back(std::move(pending.front()));
                pending.pop_front();
            }
        }
        for (auto& p : ready) {
            if (p.frame.kind == FrameKind::Tensor) {
                bool ok = false;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    // The frame has arrived here, so the destination handle is one of *this*
                    // endpoint's registrations (the sender resolved it from our hello table).
                    const auto it = regs.find(p.frame.tensor_id);
                    const uint64_t off = p.frame.step;
                    if (it != regs.end() && off <= it->second.bytes &&
                        p.frame.payload.size() <= it->second.bytes - off &&
                        it->second.dtype == p.frame.dtype && it->second.ptr != nullptr) {
                        if (!p.frame.payload.empty())
                            std::memcpy(static_cast<uint8_t*>(it->second.ptr) + off, p.frame.payload.data(),
                                        p.frame.payload.size());
                        ok = true;
                    }
                }
                // The sending stage owns the ticket: answer through the wire either way.
                std::lock_guard<std::mutex> lk(mu);
                if (ok) {
                    ack_locked(p.frame.seq);
                } else {
                    nack_locked(p.frame.seq, "destination handle is not registered");
                }
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                inbound.push_back(std::move(p.frame));
                const uint32_t seq = inbound.back().seq;
                ++stats.frames_recv;
                stats.bytes_recv += inbound.back().payload.size();
                ack_locked(seq);
            }
            cv.notify_all();
        }
    }

    Clock::time_point next_due() const {
        std::lock_guard<std::mutex> lk(mu);
        return pending.empty() ? Clock::time_point::max() : pending.front().at;
    }

    // Append whole frames from outq to txbuf.
    void refill_tx() {
        std::lock_guard<std::mutex> lk(mu);
        while (txbuf.empty() && !outq.empty()) {
            Out o = std::move(outq.front());
            outq.pop_front();
            ++in_flight;
            stats.frames_sent++;
            stats.bytes_sent += o.payload_bytes;
            txbuf = std::move(o.wire);
        }
    }

    void flush_tx() {
        std::vector<uint8_t> buf;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (txbuf.empty()) return;
            buf.swap(txbuf);
        }
        size_t off = 0;
        while (off < buf.size()) {
            const ssize_t n = ::send(fd, buf.data() + off, buf.size() - off, MSG_NOSIGNAL);
            if (n > 0) {
                off += static_cast<size_t>(n);
                continue;
            }
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                std::lock_guard<std::mutex> lk(mu);
                txbuf.insert(txbuf.begin(), buf.begin() + static_cast<long>(off), buf.end());
                return;
            }
            mark_down(errno_text("send"));
            return;
        }
    }

    void read_some() {
        uint8_t buf[65536];
        const ssize_t n = ::recv(fd, buf, sizeof buf, 0);
        if (n == 0) {
            mark_down("peer closed the connection");
            return;
        }
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) return;
            mark_down(errno_text("recv"));
            return;
        }
        std::vector<Frame> frames;
        bool broken = false;
        uint32_t bad_seq = 0;
        std::string bad_why;
        {
            std::lock_guard<std::mutex> lk(mu);
            rxbuf.insert(rxbuf.end(), buf, buf + static_cast<long>(n));
            for (;;) {
                Frame f;
                size_t used = 0;
                status::Error err;
                const Parse r = parse_frame(rxbuf.data(), rxbuf.size(), f, used, err);
                if (r == Parse::Incomplete) break;
                if (r == Parse::Error) {
                    ++stats.crc_errors;
                    // Header intact: name the failed frame. Either way the stream is not
                    // resynchronised (this step has no reconnect/replay path).
                    if (rxbuf.size() >= kFrameHeaderBytes && rd32(rxbuf.data()) == kFrameMagic)
                        bad_seq = rd32(rxbuf.data() + 16);
                    bad_why = err.message;
                    broken = true;
                    rxbuf.clear();
                    break;
                }
                rxbuf.erase(rxbuf.begin(), rxbuf.begin() + static_cast<long>(used));
                frames.push_back(std::move(f));
            }
        }
        if (broken) {
            if (bad_seq) {
                std::lock_guard<std::mutex> lk(mu);
                nack_locked(bad_seq, bad_why);
            }
            mark_down("frame CRC failure: " + bad_why);
            return;
        }
        for (auto& f : frames) on_frame(std::move(f));
    }

    void mark_down(const std::string& why) {
        down = true;
        stopping = true;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto& entry : tickets) {
                if (entry.second.status.completion == Completion::Pending)
                    entry.second.status = {Completion::Failed, {ErrorCode::ExecutionFailed, why}};
            }
            in_flight = 0;
        }
        cv.notify_all();
    }

    bool accept_peer() {
        pollfd pfd{listen_fd, POLLIN, 0};
        timespec ts{};
        ts.tv_sec = cfg.connect_timeout_ms / 1000;
        ts.tv_nsec = static_cast<long>(cfg.connect_timeout_ms % 1000) * 1000000L;
        const int rc = ::ppoll(&pfd, 1, &ts, nullptr);
        if (rc <= 0) {
            mark_down(rc == 0 ? "accept timed out" : errno_text("ppoll"));
            return false;
        }
        fd = ::accept(listen_fd, nullptr, nullptr);
        if (fd < 0) {
            mark_down(errno_text("accept"));
            return false;
        }
        set_nonblocking(fd);
        ::close(listen_fd);
        listen_fd = -1;
        return true;
    }

    void apply_nodelay() {
        const int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        set_nonblocking(fd);
    }

    void io_loop() {
        if (listen_fd >= 0) {
            if (!accept_peer()) return;
        }
        apply_nodelay();
        {
            std::lock_guard<std::mutex> lk(mu);
            hello_locked();
        }
        constexpr int64_t kIdleNs = 2'000'000; // 2 ms
        while (!stopping) {
            const auto now = Clock::now();
            const int64_t wait_ns = ns_until(next_due(), now, kIdleNs);
            timespec ts{static_cast<time_t>(wait_ns / 1000000000),
                        static_cast<long>(wait_ns % 1000000000)};
            short events = POLLIN;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!txbuf.empty() || !outq.empty()) events = static_cast<short>(events | POLLOUT);
            }
            pollfd pfd{fd, events, 0};
            const int rc = ::ppoll(&pfd, 1, &ts, nullptr);
            if (rc > 0) {
                if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                    if (pfd.revents & POLLIN) read_some();
                    if (stopping) break;
                    mark_down("socket error");
                    break;
                }
                if (pfd.revents & POLLOUT) {
                    refill_tx();
                    flush_tx();
                }
                if (pfd.revents & POLLIN) {
                    read_some();
                    if (stopping) break;
                    refill_tx();
                    flush_tx();
                }
            } else if (rc < 0 && errno != EINTR) {
                mark_down(errno_text("ppoll"));
                break;
            }
            promote_due();
            refill_tx();
            flush_tx();
        }
        promote_due();
        refill_tx();
        flush_tx();
    }

    void stop() {
        stopping = true;
        if (fd >= 0) ::shutdown(fd, SHUT_RDWR);
        if (listen_fd >= 0) ::shutdown(listen_fd, SHUT_RDWR);
        cv.notify_all();
        if (io.joinable()) io.join();
        if (fd >= 0) ::close(fd);
        fd = -1;
        if (listen_fd >= 0) ::close(listen_fd);
        listen_fd = -1;
    }
};

TcpTransport::TcpTransport(TcpConfig cfg) : cfg_(std::move(cfg)), impl_(std::make_unique<Impl>(cfg_)) {}

TcpTransport::~TcpTransport() { impl_->stop(); }

status::Error TcpTransport::start() {
    if (cfg_.ring_frames == 0 || cfg_.ring_frames > kMaxRingFrames)
        return {status::ErrorCode::InvalidInput, "ring_frames must be 1.." + std::to_string(kMaxRingFrames)};
    if (cfg_.role == Role::Listen) {
        const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0) return {status::ErrorCode::ExecutionFailed, errno_text("socket")};
        const int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(cfg_.port);
        if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
            ::close(fd);
            return {status::ErrorCode::InvalidInput, "listen host must be an IPv4 address: " + cfg_.host};
        }
        if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
            const std::string why = errno_text("bind");
            ::close(fd);
            return {status::ErrorCode::ExecutionFailed, why};
        }
        if (::listen(fd, 4) != 0) {
            const std::string why = errno_text("listen");
            ::close(fd);
            return {status::ErrorCode::ExecutionFailed, why};
        }
        sockaddr_in got{};
        socklen_t len = sizeof got;
        ::getsockname(fd, reinterpret_cast<sockaddr*>(&got), &len);
        impl_->bound_port = ntohs(got.sin_port);
        set_nonblocking(fd);
        impl_->listen_fd = fd;
    } else {
        addrinfo hints{};
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res = nullptr;
        const std::string port = std::to_string(cfg_.port);
        if (::getaddrinfo(cfg_.host.c_str(), port.c_str(), &hints, &res) != 0)
            return {status::ErrorCode::InvalidInput, "cannot resolve " + cfg_.host + ":" + port};
        const int fd = ::socket(res->ai_family, res->ai_socktype | SOCK_CLOEXEC, res->ai_protocol);
        if (fd < 0) {
            ::freeaddrinfo(res);
            return {status::ErrorCode::ExecutionFailed, errno_text("socket")};
        }
        set_nonblocking(fd);
        int rc = ::connect(fd, res->ai_addr, res->ai_addrlen);
        if (rc != 0 && errno == EINPROGRESS) {
            pollfd pfd{fd, POLLOUT, 0};
            timespec ts{cfg_.connect_timeout_ms / 1000,
                        static_cast<long>(cfg_.connect_timeout_ms % 1000) * 1000000L};
            rc = ::ppoll(&pfd, 1, &ts, nullptr);
            if (rc == 1) {
                int soerr = 0;
                socklen_t l = sizeof soerr;
                ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &l);
                rc = soerr == 0 ? 0 : -1;
            } else {
                rc = -1;
            }
        }
        ::freeaddrinfo(res);
        if (rc != 0) {
            const std::string why = errno_text("connect");
            ::close(fd);
            return {status::ErrorCode::ExecutionFailed, why};
        }
        impl_->fd = fd;
    }
    impl_->io = std::thread([this] { impl_->io_loop(); });
    return {};
}

void TcpTransport::stop() { impl_->stop(); }

uint16_t TcpTransport::local_port() const { return impl_->bound_port; }

Capabilities TcpTransport::capabilities(int32_t, int32_t) const {
    // Host buffers only: no device peer mapping, no USERPTR registration, no XGMI.
    return {};
}

bool TcpTransport::connected() const { return impl_->up.load(); }

status::Error TcpTransport::register_buffer(uint64_t handle, void* ptr, uint64_t bytes, DType dtype) {
    if (handle == 0 || ptr == nullptr || bytes == 0) return {status::ErrorCode::InvalidInput, "invalid registration"};
    if (!dtype_valid(dtype)) return {status::ErrorCode::InvalidInput, "invalid registration dtype"};
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->up) return {status::ErrorCode::Busy, "registrations must precede start()"};
    impl_->regs[handle] = Reg{ptr, bytes, dtype};
    return {};
}

void TcpTransport::corrupt_next_frame_for_test() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->corrupt_next = true;
}

Submission TcpTransport::send(Frame frame) {
    using status::ErrorCode;
    if (frame.payload.size() > kMaxFrameBytes)
        return {{}, {ErrorCode::InvalidInput, "frame exceeds the 16 MiB cap"}};
    if (!dtype_valid(frame.dtype)) return {{}, {ErrorCode::InvalidInput, "invalid frame dtype"}};
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->up || impl_->down) {
        ++impl_->stats.sends_rejected;
        return {{}, {ErrorCode::Busy, impl_->down ? "link is down" : "link is not connected"}};
    }
    if (impl_->outq.size() + impl_->in_flight >= cfg_.ring_frames) {
        ++impl_->stats.sends_rejected;
        return {{}, {ErrorCode::Busy, "outbound ring is full"}};
    }
    const uint32_t seq = ++impl_->seq_out;
    frame.seq = seq;
    frame.stage = cfg_.stage;
    frame.epoch = cfg_.epoch;
    std::vector<uint8_t> wire = encode_frame(frame);
    if (impl_->corrupt_next) {
        impl_->corrupt_next = false;
        if (wire.size() > kFrameHeaderBytes) wire.back() = static_cast<uint8_t>(wire.back() ^ 0x40u);
    }
    const uint64_t value = impl_->new_ticket_locked();
    impl_->tickets[value] = {WaitStatus{Completion::Pending, {}}, Clock::now()};
    impl_->seq_ticket[seq] = value;
    impl_->outq.push_back({std::move(wire), seq, value, frame.payload.size()});
    impl_->cv.notify_all();
    return {Ticket{value, impl_->issuer}, {}};
}

WaitStatus TcpTransport::wait(Ticket ticket, Timeout timeout) {
    using status::ErrorCode;
    if (timeout.count() < 0) return {Completion::Failed, {ErrorCode::InvalidInput, "negative timeout"}};
    if (ticket.value == 0 || ticket.issuer != impl_->issuer)
        return {Completion::Failed, {ErrorCode::InvalidInput, "foreign or zero ticket"}};
    std::unique_lock<std::mutex> lk(impl_->mu);
    const auto it = impl_->tickets.find(ticket.value);
    if (it == impl_->tickets.end())
        return {Completion::Failed, {ErrorCode::InvalidInput, "unknown ticket"}};
    auto done = [&] { return it->second.status.completion != Completion::Pending; };
    if (timeout == Timeout::max()) {
        impl_->cv.wait(lk, [&] { return done() || impl_->down.load(); });
    } else if (timeout.count() > 0) {
        impl_->cv.wait_for(lk, timeout, done);
    }
    if (!done()) {
        ++impl_->stats.timeouts;
        return {Completion::Pending, {ErrorCode::Timeout, "wait timed out"}};
    }
    return it->second.status;
}

WaitStatus TcpTransport::poll(Frame& out, Timeout timeout) {
    using status::ErrorCode;
    if (timeout.count() < 0) return {Completion::Failed, {ErrorCode::InvalidInput, "negative timeout"}};
    std::unique_lock<std::mutex> lk(impl_->mu);
    auto ready = [&] { return !impl_->inbound.empty(); };
    if (!ready()) {
        if (timeout == Timeout::max()) {
            impl_->cv.wait(lk, [&] { return ready() || impl_->down.load() || impl_->stopping.load(); });
        } else if (timeout.count() > 0) {
            impl_->cv.wait_for(lk, timeout, [&] { return ready() || impl_->down.load(); });
        }
    }
    if (!ready()) {
        if (impl_->down.load()) return {Completion::Failed, {ErrorCode::ExecutionFailed, "link is down"}};
        ++impl_->stats.timeouts;
        return {Completion::Pending, {ErrorCode::Timeout, "no inbound frame"}};
    }
    out = std::move(impl_->inbound.front());
    impl_->inbound.pop_front();
    return {Completion::Complete, {}};
}

LinkStats TcpTransport::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->stats;
}

Submission TcpTransport::submit(const Operation& op) {
    using status::ErrorCode;
    if (std::get_if<AllReduce>(&op) != nullptr)
        return {{}, {ErrorCode::Unsupported, "the TCP transport has no collective path"}};
    const Copy& c = std::get<Copy>(op);
    const bool remote = c.destination_rank != c.source_rank;
    std::unique_lock<std::mutex> lk(impl_->mu);
    CopyPlan plan;
    if (status::Error err = check_copy(c, remote, impl_->regs, impl_->peer_regs, plan))
        return {{}, std::move(err)};
    if (!remote) {
        std::memcpy(static_cast<uint8_t*>(const_cast<Reg*>(plan.dst)->ptr) + c.destination_offset_bytes,
                    static_cast<const uint8_t*>(plan.src->ptr) + c.source_offset_bytes, c.bytes);
        const uint64_t value = impl_->new_ticket_locked();
        impl_->tickets[value] = {WaitStatus{Completion::Complete, {}}, Clock::now()};
        return {Ticket{value, impl_->issuer}, {}};
    }
    Frame f;
    f.kind = FrameKind::Tensor;
    f.dtype = c.source.dtype;
    f.tensor_id = c.destination.address;
    f.step = c.destination_offset_bytes;
    const auto* base = static_cast<const uint8_t*>(plan.src->ptr) + c.source_offset_bytes;
    f.payload.assign(base, base + c.bytes);
    lk.unlock();
    return send(std::move(f));
}

// ---------------------------------------------------------------------------------------------
// In-memory reference link (same wire format, ring, CRC and schedule; no sockets)
// ---------------------------------------------------------------------------------------------
namespace {
struct LbEndpoint {
    struct Slot {
        WaitStatus status;
        Clock::time_point submitted{};
    };
    struct Out {
        std::vector<uint8_t> wire;
        uint64_t ticket = 0;
        uint64_t payload_bytes = 0;
        Clock::time_point at{};
    };

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Frame> inbound;
    std::deque<Out> outbox;
    std::map<uint64_t, Slot> tickets;
    std::map<uint64_t, Reg> regs;
    LinkMeter meter{};
    LinkStats stats;
    uint32_t stage = 0, epoch = 1, seq_out = 0, seq_in = 0, ring = 8;
    uint64_t ticket_seq = 0, in_flight = 0, issuer = 0;
    bool corrupt_next = false, closed = false;

    void finish_locked(uint64_t t, Completion c, status::Error err) {
        const auto it = tickets.find(t);
        if (it == tickets.end() || it->second.status.completion != Completion::Pending) return;
        it->second.status = {c, std::move(err)};
        if (c == Completion::Complete) {
            const double us = static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - it->second.submitted).count()) /
                              1000.0;
            stats.last_hop_us = us;
            stats.max_hop_us = std::max(stats.max_hop_us, us);
        }
        if (in_flight) --in_flight;
        cv.notify_all();
    }
    void finish(uint64_t t, Completion c, status::Error err) {
        std::lock_guard<std::mutex> lk(mu);
        finish_locked(t, c, std::move(err));
    }
};

class LoopbackLink final : public Link {
public:
    LoopbackLink(std::shared_ptr<LbEndpoint> self, std::shared_ptr<LbEndpoint> peer, uint64_t issuer)
        : self_(std::move(self)), peer_(std::move(peer)) {
        self_->issuer = issuer;
        worker_ = std::thread([this] { deliver_loop(); });
    }
    ~LoopbackLink() override {
        {
            std::lock_guard<std::mutex> lk(self_->mu);
            self_->closed = true;
        }
        self_->cv.notify_all();
        if (worker_.joinable()) worker_.join();
    }
    LoopbackLink(const LoopbackLink&) = delete;
    LoopbackLink& operator=(const LoopbackLink&) = delete;

    Kind kind() const override { return Kind::Loopback; }
    size_t rank_count() const override { return 2; }
    Capabilities capabilities(int32_t, int32_t) const override { return {}; }

    Submission send(Frame frame) override {
        using status::ErrorCode;
        if (frame.payload.size() > kMaxFrameBytes)
            return {{}, {ErrorCode::InvalidInput, "frame exceeds the 16 MiB cap"}};
        if (!dtype_valid(frame.dtype)) return {{}, {ErrorCode::InvalidInput, "invalid frame dtype"}};
        std::lock_guard<std::mutex> lk(self_->mu);
        if (self_->closed) {
            ++self_->stats.sends_rejected;
            return {{}, {ErrorCode::Busy, "link is closed"}};
        }
        if (self_->outbox.size() + self_->in_flight >= self_->ring) {
            ++self_->stats.sends_rejected;
            return {{}, {ErrorCode::Busy, "outbound ring is full"}};
        }
        const uint32_t seq = ++self_->seq_out;
        frame.seq = seq;
        frame.stage = self_->stage;
        frame.epoch = self_->epoch;
        std::vector<uint8_t> wire = encode_frame(frame);
        if (self_->corrupt_next) {
            self_->corrupt_next = false;
            if (wire.size() > kFrameHeaderBytes) wire.back() = static_cast<uint8_t>(wire.back() ^ 0x40u);
        }
        const uint64_t value = ++self_->ticket_seq;
        self_->tickets[value] = {WaitStatus{Completion::Pending, {}}, Clock::now()};
        ++self_->stats.frames_sent;
        self_->stats.bytes_sent += frame.payload.size();
        const auto at = self_->meter.deliver_at(frame.payload.size() + kFrameHeaderBytes, Clock::now());
        self_->outbox.push_back({std::move(wire), value, frame.payload.size(), at});
        self_->cv.notify_all();
        return {Ticket{value, self_->issuer}, {}};
    }

    WaitStatus wait(Ticket ticket, Timeout timeout) override {
        using status::ErrorCode;
        if (timeout.count() < 0) return {Completion::Failed, {ErrorCode::InvalidInput, "negative timeout"}};
        if (ticket.value == 0 || ticket.issuer != self_->issuer)
            return {Completion::Failed, {ErrorCode::InvalidInput, "foreign or zero ticket"}};
        std::unique_lock<std::mutex> lk(self_->mu);
        const auto it = self_->tickets.find(ticket.value);
        if (it == self_->tickets.end())
            return {Completion::Failed, {ErrorCode::InvalidInput, "unknown ticket"}};
        auto done = [&] { return it->second.status.completion != Completion::Pending; };
        if (timeout == Timeout::max()) {
            self_->cv.wait(lk, [&] { return done() || self_->closed; });
        } else if (timeout.count() > 0) {
            self_->cv.wait_for(lk, timeout, done);
        }
        if (!done()) {
            ++self_->stats.timeouts;
            return {Completion::Pending, {ErrorCode::Timeout, "wait timed out"}};
        }
        return it->second.status;
    }

    WaitStatus poll(Frame& out, Timeout timeout) override {
        using status::ErrorCode;
        if (timeout.count() < 0) return {Completion::Failed, {ErrorCode::InvalidInput, "negative timeout"}};
        std::unique_lock<std::mutex> lk(self_->mu);
        auto ready = [&] { return !self_->inbound.empty(); };
        if (!ready()) {
            if (timeout == Timeout::max()) {
                self_->cv.wait(lk, [&] { return ready() || self_->closed; });
            } else if (timeout.count() > 0) {
                self_->cv.wait_for(lk, timeout, ready);
            }
        }
        if (!ready()) {
            if (self_->closed) return {Completion::Failed, {ErrorCode::ExecutionFailed, "link is closed"}};
            ++self_->stats.timeouts;
            return {Completion::Pending, {ErrorCode::Timeout, "no inbound frame"}};
        }
        out = std::move(self_->inbound.front());
        self_->inbound.pop_front();
        return {Completion::Complete, {}};
    }

    LinkStats stats() const override {
        std::lock_guard<std::mutex> lk(self_->mu);
        return self_->stats;
    }
    uint32_t stage() const override { return self_->stage; }
    bool connected() const override {
        std::lock_guard<std::mutex> lk(self_->mu);
        return !self_->closed;
    }

    status::Error register_buffer(uint64_t handle, void* ptr, uint64_t bytes, DType dtype) override {
        if (handle == 0 || ptr == nullptr || bytes == 0)
            return {status::ErrorCode::InvalidInput, "invalid registration"};
        if (!dtype_valid(dtype)) return {status::ErrorCode::InvalidInput, "invalid registration dtype"};
        std::lock_guard<std::mutex> lk(self_->mu);
        self_->regs[handle] = Reg{ptr, bytes, dtype};
        return {};
    }

    void corrupt_next_frame_for_test() override {
        std::lock_guard<std::mutex> lk(self_->mu);
        self_->corrupt_next = true;
    }

    Submission submit(const Operation& op) override {
        using status::ErrorCode;
        if (std::get_if<AllReduce>(&op) != nullptr)
            return {{}, {ErrorCode::Unsupported, "the loopback link has no collective path"}};
        const Copy& c = std::get<Copy>(op);
        const bool remote = c.destination_rank != c.source_rank;
        std::unique_lock<std::mutex> lk(self_->mu);
        CopyPlan plan;
        status::Error checked;
        {
            // Snapshot the peer's table under its own lock, then release it: never hold both
            // endpoint locks at once (each endpoint's delivery thread takes them one at a time).
            std::map<uint64_t, Reg> peer_view;
            {
                std::lock_guard<std::mutex> pl(peer_->mu);
                peer_view = peer_->regs;
            }
            checked = check_copy(c, remote, self_->regs, peer_view, plan);
        }
        if (checked) return {{}, std::move(checked)};
        if (!remote) {
            std::memcpy(static_cast<uint8_t*>(const_cast<Reg*>(plan.dst)->ptr) + c.destination_offset_bytes,
                        static_cast<const uint8_t*>(plan.src->ptr) + c.source_offset_bytes, c.bytes);
            const uint64_t value = ++self_->ticket_seq;
            self_->tickets[value] = {WaitStatus{Completion::Complete, {}}, Clock::now()};
            return {Ticket{value, self_->issuer}, {}};
        }
        Frame f;
        f.kind = FrameKind::Tensor;
        f.dtype = c.source.dtype;
        f.tensor_id = c.destination.address;
        f.step = c.destination_offset_bytes;

        const auto* base = static_cast<const uint8_t*>(plan.src->ptr) + c.source_offset_bytes;
        f.payload.assign(base, base + c.bytes);
        lk.unlock();
        return send(std::move(f));
    }

private:
    void deliver_loop() {
        for (;;) {
            LbEndpoint::Out item;
            {
                std::unique_lock<std::mutex> lk(self_->mu);
                while (!self_->closed && self_->outbox.empty())
                    self_->cv.wait_for(lk, std::chrono::milliseconds(2));
                if (self_->closed) return;
                if (self_->outbox.front().at > Clock::now()) {
                    self_->cv.wait_until(lk, self_->outbox.front().at);
                    continue;
                }
                item = std::move(self_->outbox.front());
                self_->outbox.pop_front();
                ++self_->in_flight;
            }
            deliver(std::move(item));
        }
    }

    void deliver(LbEndpoint::Out item) {
        using status::ErrorCode;
        Frame f;
        size_t used = 0;
        status::Error err;
        const Parse r = parse_frame(item.wire.data(), item.wire.size(), f, used, err);
        if (r != Parse::Ok) {
            std::lock_guard<std::mutex> lk(self_->mu);
            ++self_->stats.crc_errors;
            self_->finish_locked(item.ticket, Completion::Failed, err);
            return;
        }
        if (f.kind == FrameKind::Tensor) {
            bool ok = false;
            {
                std::lock_guard<std::mutex> lk(peer_->mu);
                const auto it = peer_->regs.find(f.tensor_id);
                const uint64_t off = f.step;
                if (it != peer_->regs.end() && off <= it->second.bytes &&
                    f.payload.size() <= it->second.bytes - off && it->second.ptr != nullptr &&
                    it->second.dtype == f.dtype) {
                    if (!f.payload.empty())
                        std::memcpy(static_cast<uint8_t*>(it->second.ptr) + off, f.payload.data(), f.payload.size());
                    ok = true;
                }
            }
            self_->finish(item.ticket, ok ? Completion::Complete : Completion::Failed,
                          ok ? status::Error{} : status::Error{ErrorCode::ExecutionFailed,
                                                               "destination handle is not registered"});
            return;
        }
        {
            std::lock_guard<std::mutex> lk(peer_->mu);
            if (f.seq != peer_->seq_in + 1) ++peer_->stats.reordered;
            peer_->seq_in = f.seq;
            ++peer_->stats.frames_recv;
            peer_->stats.bytes_recv += f.payload.size();
            peer_->inbound.push_back(std::move(f));
            peer_->cv.notify_all();
        }
        self_->finish(item.ticket, Completion::Complete, {});
    }

    std::shared_ptr<LbEndpoint> self_, peer_;
    std::thread worker_;
};
} // namespace

std::pair<std::unique_ptr<Link>, std::unique_ptr<Link>> make_loopback_pair(const LoopbackConfig& a,
                                                                           const LoopbackConfig& b) {
    auto ea = std::make_shared<LbEndpoint>();
    auto eb = std::make_shared<LbEndpoint>();
    auto setup = [](LbEndpoint& e, const LoopbackConfig& c) {
        e.stage = c.stage;
        e.epoch = c.epoch;
        e.ring = std::max(1u, std::min(c.ring_frames, kMaxRingFrames));
        e.meter = LinkMeter(c.link);
    };
    setup(*ea, a);
    setup(*eb, b);
    return {std::make_unique<LoopbackLink>(ea, eb, next_issuer()),
            std::make_unique<LoopbackLink>(eb, ea, next_issuer())};
}

} // namespace vegajet::transport::pp

