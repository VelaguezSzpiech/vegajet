// SPDX-License-Identifier: AGPL-3.0-only
#include "core/transport/roce_transport.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "core/error_catalog.hpp"
#include "core/transport/link_internal.hpp"

namespace vegajet::transport::pp {
namespace {

using status::ErrorCode;

// Completion ids are bucketed by kind so one CQ can carry all three.
constexpr uint64_t kTxBase = 1ull << 40, kRxBase = 2ull << 40, kWrBase = 3ull << 40;
constexpr uint32_t kHelloMagic = 0x45434f52u; // "ROCE"

// Stable VJ-E codes; see docs/TROUBLESHOOTING.md.
constexpr const char* kCodeNoLibrary = "VJ-E0049";
constexpr const char* kCodeNoDevice = "VJ-E0050";
constexpr const char* kCodeNoGid = "VJ-E0051";
constexpr const char* kCodeMtuMismatch = "VJ-E0052";

status::Error refusal(ErrorCode code, const char* vj_code, const std::string& what) {
    return {code, vegajet::err::line(vj_code, what)};
}

bool mtu_supported(uint32_t mtu) {
    return mtu == 256 || mtu == 512 || mtu == 1024 || mtu == 2048 || mtu == 4096;
}

std::string gid_text(const roce::Gid& gid) {
    char buf[64];
    // RoCEv2 GIDs are IPv4-mapped: ::ffff:a.b.c.d. Anything else prints as raw bytes.
    if (gid[10] == 0xff && gid[11] == 0xff) {
        std::snprintf(buf, sizeof buf, "%u.%u.%u.%u", gid[12], gid[13], gid[14], gid[15]);
    } else {
        std::snprintf(buf, sizeof buf, "%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x",
                      gid[0], gid[1], gid[2], gid[3], gid[4], gid[5], gid[6], gid[7], gid[8], gid[9], gid[10], gid[11],
                      gid[12], gid[13], gid[14], gid[15]);
    }
    return buf;
}

} // namespace

struct RoceTransport::Impl {
    struct Slot {
        uint8_t* buf = nullptr;
        size_t bytes = 0;
        roce::MrHandle mr;
        bool busy = false;
        uint64_t ticket = 0; // ticket awaiting the peer ACK for this slot
    };
    struct MrEntry {
        void* ptr = nullptr;
        size_t bytes = 0;
        int mr = 0;
        roce::MrHandle handle;
    };
    struct RegMr {
        uint64_t bytes = 0;
        uint64_t addr = 0; // local VA, or the peer's VA for the peer table
        uint32_t rkey = 0;
    };
    struct Tk {
        WaitStatus status;
        Clock::time_point submitted{};
    };

    explicit Impl(RoceConfig c) : cfg(std::move(c)), issuer(detail::next_issuer()) {}
    ~Impl() { stop(); }

    RoceConfig cfg;
    uint64_t issuer = 0;

    // Data plane.
    std::shared_ptr<roce::Verbs> verbs;
    std::string device_name;
    roce::DeviceInfo dev;
    uint32_t gid_index = 0;
    roce::Gid gid{};
    int ctx = 0, pd = 0, cq = 0, qp = 0;
    roce::QpInfo local_qp, peer_qp;
    std::vector<Slot> tx, rx;
    std::vector<MrEntry> mrs;
    std::map<std::pair<uint64_t, uint64_t>, size_t> mr_index;

    // Control plane.
    int ctrl_fd = -1, listen_fd = -1;
    uint16_t bound_port = 0;
    std::vector<uint8_t> ctrl_in, ctrl_out;

    std::thread io;
    std::atomic<bool> stopping{false}, up{false}, down{false};

    mutable std::mutex mu;
    std::condition_variable cv;
    std::deque<Frame> inbound;
    std::map<uint64_t, Tk> tickets;
    std::map<uint32_t, uint64_t> seq_ticket;   // outbound seq -> ticket value awaiting the ACK
    std::map<uint64_t, uint64_t> write_ticket; // WRITE wr_id -> ticket value
    std::map<uint64_t, detail::Reg> regs, peer_regs;
    std::map<uint64_t, RegMr> reg_mr, peer_mr;
    uint32_t seq_out = 0, seq_in = 0;
    uint64_t ticket_seq = 0, write_seq = 0, in_flight = 0;
    bool corrupt_next = false;
    bool torn_down = false;
    LinkStats stats;
    RoceStats rstats;

    // -----------------------------------------------------------------------------------------
    // Device / QP setup
    // -----------------------------------------------------------------------------------------
    status::Error resolve_verbs() {
        if (cfg.verbs) {
            verbs = cfg.verbs;
            return {};
        }
        std::string why;
        verbs = roce::system_verbs(&why);
        if (!verbs) return refusal(ErrorCode::Unsupported, kCodeNoLibrary, why);
        return {};
    }

    status::Error open_device() {
        std::string why;
        const auto names = verbs->list_devices(&why);
        if (names.empty())
            return refusal(ErrorCode::Unsupported, kCodeNoDevice,
                           why.empty() ? "the provider lists no RDMA device (no mlx5/rxe port up?)" : why);
        if (cfg.device.empty()) {
            if (names.size() != 1)
                return refusal(ErrorCode::Unsupported, kCodeNoDevice,
                               "no device configured and the provider lists " + std::to_string(names.size()) +
                                   " devices; set device");
            device_name = names.front();
        } else {
            if (std::find(names.begin(), names.end(), cfg.device) == names.end())
                return refusal(ErrorCode::Unsupported, kCodeNoDevice,
                               "no RDMA device named " + cfg.device + " (provider lists " + names.front() +
                                   (names.size() > 1 ? ", ..." : "") + ")");
            device_name = cfg.device;
        }
        if (!verbs->query_device(device_name, &dev, &why))
            return refusal(ErrorCode::Unsupported, kCodeNoDevice, device_name + ": " + why);
        if (dev.link_layer != 2)
            return refusal(ErrorCode::Unsupported, kCodeNoGid,
                           "device " + device_name + " port " + std::to_string(dev.active_port) +
                               " is not an Ethernet port, so it has no RoCEv2 GID");
        if (!mtu_supported(cfg.mtu))
            return refusal(ErrorCode::InvalidInput, kCodeMtuMismatch,
                           "unsupported path MTU " + std::to_string(cfg.mtu) + " (256/512/1024/2048/4096)");
        if (dev.active_mtu != 0 && cfg.mtu > dev.active_mtu)
            return refusal(ErrorCode::InvalidInput, kCodeMtuMismatch,
                           "device " + device_name + " negotiated an MTU of " + std::to_string(dev.active_mtu) +
                               " B but the transport asked for " + std::to_string(cfg.mtu) + " B");
        if (!verbs->open(device_name, &ctx, &why))
            return refusal(ErrorCode::Unsupported, kCodeNoDevice, device_name + ": " + why);

        // GID selection: an explicit index is honoured exactly (and refused if it is not RoCEv2);
        // -1 scans the table for the first RoCEv2 (Ethernet) entry.
        const uint32_t count = std::max<uint32_t>(dev.gid_count, 1);
        int chosen = -1;
        std::string last_why;
        if (cfg.gid_index >= 0) {
            if (!verbs->query_gid(ctx, cfg.ib_port, static_cast<uint32_t>(cfg.gid_index), &gid, &gid_index, &why))
                return refusal(ErrorCode::Unsupported, kCodeNoGid,
                               "GID index " + std::to_string(cfg.gid_index) + ": " + why);
            if (gid_index != 2)
                return refusal(ErrorCode::Unsupported, kCodeNoGid,
                               "GID index " + std::to_string(cfg.gid_index) + " on " + device_name +
                                   " is not a RoCEv2 entry (only RoCEv2 is supported)");
            chosen = cfg.gid_index;
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                roce::Gid g{};
                uint32_t type = 0;
                if (!verbs->query_gid(ctx, cfg.ib_port, i, &g, &type, &last_why)) continue;
                bool zero = true;
                for (uint8_t b : g)
                    zero = zero && b == 0;
                if (type == 2 && !zero) {
                    gid = g;
                    gid_index = i;
                    chosen = static_cast<int>(i);
                    break;
                }
            }
            if (chosen < 0)
                return refusal(ErrorCode::Unsupported, kCodeNoGid,
                               "no RoCEv2 GID on " + device_name + " port " + std::to_string(cfg.ib_port) + " (" +
                                   std::to_string(count) + " entries, none IPv4/RoCEv2" +
                                   (last_why.empty() ? "" : ": " + last_why) + ")");
        }

        if (!verbs->alloc_pd(ctx, &pd, &why))
            return refusal(ErrorCode::ExecutionFailed, kCodeNoDevice, "alloc_pd: " + why);
        if (!verbs->create_cq(ctx, cfg.qp_depth * 2 + 16, &cq, &why))
            return refusal(ErrorCode::ExecutionFailed, kCodeNoDevice, "create_cq: " + why);
        roce::QpParams params;
        params.send_wr = cfg.ring_frames;
        params.recv_wr = cfg.qp_depth;
        params.max_send_sge = 1;
        params.max_recv_sge = 1;
        params.gid_index = static_cast<uint32_t>(chosen);
        if (!verbs->create_qp(pd, cq, params, &qp, &why))
            return refusal(ErrorCode::ExecutionFailed, kCodeNoDevice, "create_qp: " + why);
        if (!verbs->modify_qp(qp, roce::QpState::Init, {}, &why))
            return refusal(ErrorCode::ExecutionFailed, kCodeNoDevice, "modify_qp(INIT): " + why);
        ++rstats.qp_transitions;
        if (!verbs->query_qp(qp, &local_qp, &why))
            return refusal(ErrorCode::ExecutionFailed, kCodeNoDevice, "query_qp: " + why);
        local_qp.gid = gid;
        local_qp.port = cfg.ib_port;
        local_qp.mtu = cfg.mtu;
        local_qp.traffic_class = cfg.traffic_class;
        rstats.device = device_name;
        rstats.gid = gid_text(gid);
        rstats.gid_index = gid_index;
        rstats.qpn = local_qp.qpn;
        rstats.mtu = cfg.mtu;
        return {};
    }

    status::Error ensure_mr(void* ptr, size_t bytes, roce::MrHandle* out) {
        const auto key = std::make_pair(reinterpret_cast<uint64_t>(ptr), static_cast<uint64_t>(bytes));
        const auto hit = mr_index.find(key);
        if (hit != mr_index.end()) {
            *out = mrs[hit->second].handle;
            ++rstats.mr_hits;
            return {};
        }
        MrEntry entry;
        entry.ptr = ptr;
        entry.bytes = bytes;
        std::string why;
        if (!verbs->reg_mr(pd, ptr, bytes, &entry.handle, &entry.mr, &why)) {
            return {ErrorCode::ExecutionFailed,
                    "ibv_reg_mr(" + std::to_string(bytes) + " B): " + why +
                        " -- raise RLIMIT_MEMLOCK (ulimit -l) or the device registration limit"};
        }
        mr_index[key] = mrs.size();
        mrs.push_back(entry);
        ++rstats.mr_registrations;
        rstats.mr_entries = mrs.size();
        *out = entry.handle;
        return {};
    }

    void* alloc_pages(size_t bytes) {
        void* p = nullptr;
        return ::posix_memalign(&p, 4096, bytes) == 0 ? p : nullptr;
    }

    status::Error prepare_buffers() {
        const size_t slot_bytes = cfg.max_frame_bytes;
        tx.resize(cfg.ring_frames);
        rx.resize(cfg.qp_depth);
        for (size_t i = 0; i < tx.size(); ++i) {
            tx[i].bytes = slot_bytes;
            tx[i].buf = static_cast<uint8_t*>(alloc_pages(slot_bytes));
            if (tx[i].buf == nullptr) return {ErrorCode::ExecutionFailed, "out of memory for the send ring"};
            const auto e = ensure_mr(tx[i].buf, slot_bytes, &tx[i].mr);
            if (e) return e;
        }
        for (size_t i = 0; i < rx.size(); ++i) {
            rx[i].bytes = slot_bytes;
            rx[i].buf = static_cast<uint8_t*>(alloc_pages(slot_bytes));
            if (rx[i].buf == nullptr) return {ErrorCode::ExecutionFailed, "out of memory for the receive ring"};
            const auto e = ensure_mr(rx[i].buf, slot_bytes, &rx[i].mr);
            if (e) return e;
        }
        for (const auto& kv : regs) {
            roce::MrHandle h;
            const auto e = ensure_mr(kv.second.ptr, kv.second.bytes, &h);
            if (e) return e;
            // Published to the peer in the hello: its HCA needs addr+rkey for RDMA WRITE.
            reg_mr[kv.first] = RegMr{kv.second.bytes, reinterpret_cast<uint64_t>(kv.second.ptr), h.rkey};
        }
        return {};
    }

    // -----------------------------------------------------------------------------------------
    // Control channel: QP parameters + registration table, then one-byte ACK/NACK messages
    // -----------------------------------------------------------------------------------------
    std::vector<uint8_t> hello_payload() const {
        std::vector<uint8_t> p;
        detail::push32(p, kHelloMagic);
        detail::push32(p, static_cast<uint32_t>(reg_mr.size()));
        for (const auto& kv : reg_mr) {
            detail::push64(p, kv.first);
            detail::push64(p, kv.second.bytes);
            detail::push32(p, static_cast<uint32_t>(regs.at(kv.first).dtype));
            detail::push32(p, kv.second.rkey);
            detail::push64(p, kv.second.addr);
        }
        detail::push32(p, local_qp.qpn);
        detail::push32(p, local_qp.psn);
        detail::push32(p, local_qp.mtu);
        p.insert(p.end(), local_qp.gid.begin(), local_qp.gid.end());
        p.push_back(local_qp.port);
        p.push_back(0);
        p.push_back(0);
        p.push_back(0);
        detail::push32(p, local_qp.traffic_class);
        detail::push32(p, cfg.stage);
        detail::push32(p, cfg.epoch);
        return p;
    }

    status::Error parse_hello(const Frame& f) {
        const auto& p = f.payload;
        size_t at = 0;
        auto need = [&](size_t n) { return at + n <= p.size(); };
        if (!need(8) || detail::rd32(p.data()) != kHelloMagic)
            return {ErrorCode::ExecutionFailed, "handshake: bad hello magic"};
        at = 4;
        const uint32_t nreg = detail::rd32(p.data() + at);
        at += 4;
        if (nreg > 4096) return {ErrorCode::ExecutionFailed, "handshake: too many registrations"};
        std::map<uint64_t, detail::Reg> table;
        std::map<uint64_t, RegMr> remote;
        for (uint32_t i = 0; i < nreg; ++i) {
            if (!need(32)) return {ErrorCode::ExecutionFailed, "handshake: truncated registration table"};
            const uint64_t handle = detail::rd64(p.data() + at);
            const uint64_t bytes = detail::rd64(p.data() + at + 8);
            const uint32_t dtype = detail::rd32(p.data() + at + 16);
            const uint32_t rkey = detail::rd32(p.data() + at + 20);
            const uint64_t addr = detail::rd64(p.data() + at + 24);
            at += 32;
            if (handle == 0 || bytes == 0 || dtype > static_cast<uint32_t>(DType::U32))
                return {ErrorCode::ExecutionFailed, "handshake: invalid peer registration"};
            table[handle] = detail::Reg{nullptr, bytes, static_cast<DType>(dtype)};
            remote[handle] = RegMr{bytes, addr, rkey};
        }
        if (!need(4 + 4 + 4 + 16 + 4 + 4 + 4 + 4))
            return {ErrorCode::ExecutionFailed, "handshake: truncated QP parameters"};
        peer_qp.qpn = detail::rd32(p.data() + at);
        peer_qp.psn = detail::rd32(p.data() + at + 4);
        peer_qp.mtu = detail::rd32(p.data() + at + 8);
        std::memcpy(peer_qp.gid.data(), p.data() + at + 12, 16);
        peer_qp.port = p[at + 28];
        peer_qp.traffic_class = detail::rd32(p.data() + at + 32);
        std::lock_guard<std::mutex> lk(mu);
        peer_regs = std::move(table);
        peer_mr = std::move(remote);
        rstats.peer_qpn = peer_qp.qpn;
        return {};
    }

    status::Error read_frame_blocking(Frame& f, std::string* why) {
        uint8_t tmp[4096];
        for (;;) {
            size_t used = 0;
            status::Error err;
            const Parse r = parse_frame(ctrl_in.data(), ctrl_in.size(), f, used, err);
            if (r == Parse::Ok) {
                ctrl_in.erase(ctrl_in.begin(), ctrl_in.begin() + static_cast<long>(used));
                return {};
            }
            if (r == Parse::Error) {
                *why = err.message;
                return {ErrorCode::ExecutionFailed, err.message};
            }
            const ssize_t n = ::recv(ctrl_fd, tmp, sizeof tmp, 0);
            if (n == 0) {
                *why = "peer closed the connection during the handshake";
                return {ErrorCode::ExecutionFailed, *why};
            }
            if (n < 0) {
                if (errno == EINTR) continue;
                *why = detail::errno_text("recv");
                return {ErrorCode::ExecutionFailed, *why};
            }
            ctrl_in.insert(ctrl_in.end(), tmp, tmp + static_cast<long>(n));
        }
    }

    status::Error write_all(const std::vector<uint8_t>& buf) {
        size_t off = 0;
        while (off < buf.size()) {
            const ssize_t n = ::send(ctrl_fd, buf.data() + off, buf.size() - off, MSG_NOSIGNAL);
            if (n > 0) {
                off += static_cast<size_t>(n);
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            return {ErrorCode::ExecutionFailed, detail::errno_text("send")};
        }
        return {};
    }

    status::Error open_control() {
        if (cfg.role == Role::Listen) {
            const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
            if (fd < 0) return {ErrorCode::ExecutionFailed, detail::errno_text("socket")};
            const int one = 1;
            ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(cfg.port);
            if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
                ::close(fd);
                return {ErrorCode::InvalidInput, "listen host must be an IPv4 address: " + cfg.host};
            }
            if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 || ::listen(fd, 4) != 0) {
                const std::string why = detail::errno_text("bind/listen");
                ::close(fd);
                return {ErrorCode::ExecutionFailed, why};
            }
            sockaddr_in got{};
            socklen_t len = sizeof got;
            ::getsockname(fd, reinterpret_cast<sockaddr*>(&got), &len);
            bound_port = ntohs(got.sin_port);
            detail::set_nonblocking(fd);
            listen_fd = fd;
            pollfd pfd{fd, POLLIN, 0};
            timespec ts{cfg.connect_timeout_ms / 1000, static_cast<long>(cfg.connect_timeout_ms % 1000) * 1000000L};
            const int rc = ::ppoll(&pfd, 1, &ts, nullptr);
            if (rc <= 0)
                return {ErrorCode::Busy, rc == 0 ? "control-plane accept timed out" : detail::errno_text("ppoll")};
            ctrl_fd = ::accept(fd, nullptr, nullptr);
            if (ctrl_fd < 0) return {ErrorCode::ExecutionFailed, detail::errno_text("accept")};
            ::close(listen_fd);
            listen_fd = -1;
        } else {
            addrinfo hints{};
            hints.ai_family = AF_INET;
            hints.ai_socktype = SOCK_STREAM;
            addrinfo* res = nullptr;
            const std::string port = std::to_string(cfg.port);
            if (::getaddrinfo(cfg.host.c_str(), port.c_str(), &hints, &res) != 0)
                return {ErrorCode::InvalidInput, "cannot resolve " + cfg.host + ":" + port};
            const int fd = ::socket(res->ai_family, res->ai_socktype | SOCK_CLOEXEC, res->ai_protocol);
            if (fd < 0) {
                ::freeaddrinfo(res);
                return {ErrorCode::ExecutionFailed, detail::errno_text("socket")};
            }
            detail::set_nonblocking(fd);
            int rc = ::connect(fd, res->ai_addr, res->ai_addrlen);
            if (rc != 0 && errno == EINPROGRESS) {
                pollfd pfd{fd, POLLOUT, 0};
                timespec ts{cfg.connect_timeout_ms / 1000, static_cast<long>(cfg.connect_timeout_ms % 1000) * 1000000L};
                rc = ::ppoll(&pfd, 1, &ts, nullptr) == 1 ? 0 : -1;
                if (rc == 0) {
                    int soerr = 0;
                    socklen_t l = sizeof soerr;
                    ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &l);
                    if (soerr != 0) {
                        errno = soerr;
                        rc = -1;
                    }
                }
            }
            ::freeaddrinfo(res);
            if (rc != 0) {
                const std::string why = detail::errno_text("connect");
                ::close(fd);
                return {ErrorCode::ExecutionFailed, why};
            }
            ctrl_fd = fd;
        }
        const int one = 1;
        ::setsockopt(ctrl_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        // The handshake below is blocking with SO_RCVTIMEO; start() switches back to nonblocking
        // once the QP parameters are exchanged.
        {
            const int flags = ::fcntl(ctrl_fd, F_GETFL, 0);
            if (flags >= 0) ::fcntl(ctrl_fd, F_SETFL, flags & ~O_NONBLOCK);
        }
        timeval tv{cfg.connect_timeout_ms / 1000, (cfg.connect_timeout_ms % 1000) * 1000};
        ::setsockopt(ctrl_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        ::setsockopt(ctrl_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        return {};
    }

    status::Error handshake() {
        Frame hello;
        hello.kind = FrameKind::Control;
        hello.flags = kFlagHello;
        hello.stage = cfg.stage;
        hello.epoch = cfg.epoch;
        hello.payload = hello_payload();
        auto e = write_all(encode_frame(hello));
        if (e) return e;
        Frame peer;
        std::string why;
        e = read_frame_blocking(peer, &why);
        if (e) return e;
        if (peer.kind != FrameKind::Control || (peer.flags & kFlagHello) == 0)
            return {ErrorCode::ExecutionFailed, "handshake: the first peer message is not a hello"};
        e = parse_hello(peer);
        if (e) return e;
        if (peer_qp.mtu != cfg.mtu)
            return refusal(ErrorCode::InvalidInput, kCodeMtuMismatch,
                           "path MTU mismatch: local " + std::to_string(cfg.mtu) + " B, peer " +
                               std::to_string(peer_qp.mtu) + " B");
        if (!verbs->modify_qp(qp, roce::QpState::Rtr, peer_qp, &why))
            return refusal(ErrorCode::ExecutionFailed, kCodeNoDevice, "modify_qp(RTR): " + why);
        if (!verbs->modify_qp(qp, roce::QpState::Rts, peer_qp, &why))
            return refusal(ErrorCode::ExecutionFailed, kCodeNoDevice, "modify_qp(RTS): " + why);
        rstats.qp_transitions += 2;
        // One RECV per receive-ring slot, before any SEND can arrive.
        for (size_t i = 0; i < rx.size(); ++i) {
            roce::RecvWr wr;
            wr.sge = {reinterpret_cast<uint64_t>(rx[i].buf), static_cast<uint32_t>(rx[i].bytes), rx[i].mr.lkey};
            wr.wr_id = kRxBase + i;
            if (!verbs->post_recv(qp, wr, &why))
                return refusal(ErrorCode::ExecutionFailed, kCodeNoDevice, "post_recv: " + why);
        }
        return {};
    }

    status::Error start() {
        if (cfg.ring_frames == 0 || cfg.ring_frames > kRoceMaxRingFrames)
            return {ErrorCode::InvalidInput, "ring_frames must be 1.." + std::to_string(kRoceMaxRingFrames)};
        if (cfg.qp_depth < cfg.ring_frames)
            return {ErrorCode::InvalidInput, "qp_depth must be >= ring_frames (one RECV per in-flight frame)"};
        if (cfg.max_frame_bytes < kFrameHeaderBytes + 1)
            return {ErrorCode::InvalidInput, "max_frame_bytes must hold at least one frame header"};
        if (cfg.max_frame_bytes > kMaxFrameBytes)
            return {ErrorCode::InvalidInput, "max_frame_bytes must be <= the 16 MiB frame cap"};
        auto e = resolve_verbs();
        if (!e) e = open_device();
        if (!e) e = prepare_buffers();
        if (!e) e = open_control();
        if (!e) e = handshake();
        if (e) {
            teardown();
            return e;
        }
        // Drain the handshake timeout, then run nonblocking.
        timeval zero{0, 0};
        ::setsockopt(ctrl_fd, SOL_SOCKET, SO_RCVTIMEO, &zero, sizeof zero);
        ::setsockopt(ctrl_fd, SOL_SOCKET, SO_SNDTIMEO, &zero, sizeof zero);
        detail::set_nonblocking(ctrl_fd);
        up = true;
        cv.notify_all();
        io = std::thread([this] { io_loop(); });
        return {};
    }

    // -----------------------------------------------------------------------------------------
    // Progress
    // -----------------------------------------------------------------------------------------
    void on_send_done(size_t slot, const roce::Wc& w) {
        std::lock_guard<std::mutex> lk(mu);
        if (slot < tx.size()) tx[slot].busy = false;
        if (w.ok) return; // the ticket completes on the peer's ACK
        if (w.status == 9) ++rstats.rnr_errors;
        auto it = tickets.find(tx[slot].ticket);
        if (it != tickets.end() && it->second.status.completion == Completion::Pending) {
            it->second.status = {
                Completion::Failed,
                {ErrorCode::ExecutionFailed, w.status == 9 ? "SEND failed: the peer had no posted receive buffer (RNR)"
                                                           : "SEND completion status " + std::to_string(w.status)}};
            if (in_flight > 0) --in_flight;
        }
        cv.notify_all();
    }

    void on_write_done(const roce::Wc& w) {
        std::lock_guard<std::mutex> lk(mu);
        const auto wt = write_ticket.find(w.wr_id);
        if (wt == write_ticket.end()) return;
        auto it = tickets.find(wt->second);
        if (it != tickets.end()) {
            it->second.status = {w.ok ? Completion::Complete : Completion::Failed,
                                 w.ok ? status::Error{}
                                      : status::Error{ErrorCode::ExecutionFailed,
                                                      "RDMA WRITE completion status " + std::to_string(w.status)}};
        }
        write_ticket.erase(wt);
        cv.notify_all();
    }

    void queue_ctrl_locked(FrameKind kind, uint32_t seq, const std::string& why) {
        Frame f;
        f.kind = kind;
        f.seq = seq;
        f.payload.assign(why.begin(), why.end());
        const auto wire = encode_frame(f);
        ctrl_out.insert(ctrl_out.end(), wire.begin(), wire.end());
    }

    void on_recv(size_t slot, const roce::Wc& w) {
        if (slot >= rx.size()) return;
        if (!w.ok) {
            std::lock_guard<std::mutex> lk(mu);
            ++stats.crc_errors;
            if (w.status == 9) ++rstats.rnr_errors;
        } else {
            Frame f;
            size_t used = 0;
            status::Error err;
            const Parse r = parse_frame(rx[slot].buf, w.bytes, f, used, err);
            std::lock_guard<std::mutex> lk(mu);
            if (r == Parse::Ok) {
                if (f.seq != seq_in + 1) ++stats.reordered;
                seq_in = f.seq;
                ++stats.frames_recv;
                stats.bytes_recv += f.payload.size();
                const uint32_t seq = f.seq;
                inbound.push_back(std::move(f));
                queue_ctrl_locked(FrameKind::Ack, seq, {});
                cv.notify_all();
            } else {
                // SEND delivers whole frames, so anything but Ok is a corrupt frame: count it, name
                // the sender's seq when the header survived, and never resynchronise.
                ++stats.crc_errors;
                uint32_t bad_seq = 0;
                if (w.bytes >= kFrameHeaderBytes && detail::rd32(rx[slot].buf) == kFrameMagic)
                    bad_seq = detail::rd32(rx[slot].buf + 16);
                if (bad_seq) queue_ctrl_locked(FrameKind::Nack, bad_seq, err.message);
            }
        }
        roce::RecvWr wr;
        wr.sge = {reinterpret_cast<uint64_t>(rx[slot].buf), static_cast<uint32_t>(rx[slot].bytes), rx[slot].mr.lkey};
        wr.wr_id = kRxBase + slot;
        std::string why;
        if (!verbs->post_recv(qp, wr, &why)) mark_down_locked("post_recv: " + why);
    }

    void on_ctrl_frame(Frame f) {
        if (f.kind == FrameKind::Ack) {
            std::lock_guard<std::mutex> lk(mu);
            finish_send_locked(f.seq, Completion::Complete, {}, true);
            return;
        }
        if (f.kind == FrameKind::Nack) {
            std::lock_guard<std::mutex> lk(mu);
            ++stats.nacks;
            const std::string why(f.payload.begin(), f.payload.end());
            finish_send_locked(f.seq, Completion::Failed,
                               {ErrorCode::ExecutionFailed, why.empty() ? "peer rejected the frame" : why}, true);
            return;
        }
        if (f.kind == FrameKind::Control && (f.flags & kFlagEos)) {
            std::lock_guard<std::mutex> lk(mu);
            mark_down_locked("peer ended the stream");
        }
    }

    void finish_send_locked(uint32_t seq, Completion c, status::Error e, bool measured) {
        const auto sit = seq_ticket.find(seq);
        if (sit == seq_ticket.end()) return;
        const auto it = tickets.find(sit->second);
        if (it != tickets.end() && it->second.status.completion == Completion::Pending) {
            it->second.status = {c, e};
            if (in_flight > 0) --in_flight;
            if (measured && c == Completion::Complete) {
                const double us = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                          Clock::now() - it->second.submitted)
                                                          .count()) /
                                  1000.0;
                stats.last_hop_us = us;
                stats.max_hop_us = std::max(stats.max_hop_us, us);
            }
        }
        seq_ticket.erase(sit);
        cv.notify_all();
    }

    void drain_cq() {
        roce::Wc batch[32];
        for (;;) {
            const int n = verbs->poll_cq(cq, batch, 32);
            if (n <= 0) return;
            for (int i = 0; i < n; ++i) {
                const roce::Wc& w = batch[i];
                if (w.is_recv) {
                    on_recv(static_cast<size_t>(w.wr_id - kRxBase), w);
                } else if (w.wr_id >= kWrBase) {
                    on_write_done(w);
                } else {
                    on_send_done(static_cast<size_t>(w.wr_id - kTxBase), w);
                }
            }
            if (n < 32) return;
        }
    }

    void flush_ctrl() {
        std::vector<uint8_t> buf;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (ctrl_out.empty()) return;
            buf.swap(ctrl_out);
        }
        size_t off = 0;
        while (off < buf.size()) {
            const ssize_t n = ::send(ctrl_fd, buf.data() + off, buf.size() - off, MSG_NOSIGNAL);
            if (n > 0) {
                off += static_cast<size_t>(n);
                continue;
            }
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                std::lock_guard<std::mutex> lk(mu);
                ctrl_out.insert(ctrl_out.begin(), buf.begin() + static_cast<long>(off), buf.end());
                return;
            }
            if (n < 0 && errno == EINTR) continue;
            std::lock_guard<std::mutex> lk(mu);
            mark_down_locked(detail::errno_text("send"));
            return;
        }
    }

    void read_ctrl() {
        uint8_t buf[4096];
        const ssize_t n = ::recv(ctrl_fd, buf, sizeof buf, 0);
        if (n == 0) {
            std::lock_guard<std::mutex> lk(mu);
            mark_down_locked("peer closed the control channel");
            return;
        }
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return;
            std::lock_guard<std::mutex> lk(mu);
            mark_down_locked(detail::errno_text("recv"));
            return;
        }
        std::vector<Frame> frames;
        {
            std::lock_guard<std::mutex> lk(mu);
            ctrl_in.insert(ctrl_in.end(), buf, buf + static_cast<long>(n));
            for (;;) {
                Frame f;
                size_t used = 0;
                status::Error err;
                const Parse r = parse_frame(ctrl_in.data(), ctrl_in.size(), f, used, err);
                if (r == Parse::Incomplete) break;
                if (r == Parse::Error) {
                    mark_down_locked("control-plane CRC failure: " + err.message);
                    return;
                }
                ctrl_in.erase(ctrl_in.begin(), ctrl_in.begin() + static_cast<long>(used));
                frames.push_back(std::move(f));
            }
        }
        for (auto& f : frames)
            on_ctrl_frame(std::move(f));
    }

    void mark_down_locked(const std::string& why) {
        down = true;
        stopping = true;
        for (auto& entry : tickets) {
            if (entry.second.status.completion == Completion::Pending)
                entry.second.status = {Completion::Failed, {ErrorCode::ExecutionFailed, why}};
        }
        in_flight = 0;
        cv.notify_all();
    }

    void io_loop() {
        constexpr int64_t kIdleNs = 200'000; // 200 us: completion polling, no event channel (documented)
        while (!stopping) {
            short events = POLLIN;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!ctrl_out.empty()) events = static_cast<short>(events | POLLOUT);
            }
            pollfd pfd{ctrl_fd, events, 0};
            timespec ts{0, static_cast<long>(kIdleNs)};
            const int rc = ::ppoll(&pfd, 1, &ts, nullptr);
            if (rc > 0) {
                if (pfd.revents & POLLIN) read_ctrl();
                if (stopping) break;
                if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                    std::lock_guard<std::mutex> lk(mu);
                    mark_down_locked("control socket error");
                    break;
                }
            } else if (rc < 0 && errno != EINTR) {
                std::lock_guard<std::mutex> lk(mu);
                mark_down_locked(detail::errno_text("ppoll"));
                break;
            }
            drain_cq();
            flush_ctrl();
        }
        drain_cq();
        flush_ctrl();
    }

    void teardown() {
        if (torn_down) return;
        torn_down = true;
        if (verbs) {
            std::string why;
            for (const auto& m : mrs)
                verbs->dereg_mr(m.mr);
            mrs.clear();
            mr_index.clear();
            if (qp != 0) verbs->destroy_qp(qp);
            if (cq != 0) verbs->destroy_cq(cq);
            if (pd != 0) verbs->dealloc_pd(pd);
            if (ctx != 0) verbs->close(ctx);
        }
        qp = cq = pd = ctx = 0;
        for (auto& s : tx)
            if (s.buf != nullptr) ::free(s.buf);
        for (auto& s : rx)
            if (s.buf != nullptr) ::free(s.buf);
        tx.clear();
        rx.clear();
        if (ctrl_fd >= 0) ::close(ctrl_fd);
        ctrl_fd = -1;
        if (listen_fd >= 0) ::close(listen_fd);
        listen_fd = -1;
    }

    void stop() {
        stopping = true;
        if (ctrl_fd >= 0) ::shutdown(ctrl_fd, SHUT_RDWR);
        if (listen_fd >= 0) ::shutdown(listen_fd, SHUT_RDWR);
        cv.notify_all();
        if (io.joinable()) io.join();
        teardown();
        up = false;
    }

    // -----------------------------------------------------------------------------------------
    // Contract face
    // -----------------------------------------------------------------------------------------
    Submission send(Frame f) {
        if (f.payload.size() > kMaxFrameBytes) return {{}, {ErrorCode::InvalidInput, "frame exceeds the 16 MiB cap"}};
        if (f.payload.size() + kFrameHeaderBytes > cfg.max_frame_bytes)
            return {{},
                    {ErrorCode::InvalidInput, "frame of " + std::to_string(f.payload.size()) +
                                                  " B exceeds max_frame_bytes (" + std::to_string(cfg.max_frame_bytes) +
                                                  " B)"}};
        if (!detail::dtype_valid(f.dtype)) return {{}, {ErrorCode::InvalidInput, "invalid frame dtype"}};
        std::lock_guard<std::mutex> lk(mu);
        if (!up || down) {
            ++stats.sends_rejected;
            return {{}, {ErrorCode::Busy, down ? "link is down" : "link is not connected"}};
        }
        if (in_flight >= cfg.ring_frames) {
            ++stats.sends_rejected;
            return {{}, {ErrorCode::Busy, "outbound ring is full"}};
        }
        size_t slot = tx.size();
        for (size_t i = 0; i < tx.size(); ++i)
            if (!tx[i].busy) {
                slot = i;
                break;
            }
        if (slot == tx.size()) {
            ++stats.sends_rejected;
            return {{}, {ErrorCode::Busy, "outbound ring is full"}};
        }
        f.stage = cfg.stage;
        f.epoch = cfg.epoch;
        f.seq = ++seq_out;
        const auto wire = encode_frame(f);
        Slot& s = tx[slot];
        std::memcpy(s.buf, wire.data(), wire.size());
        if (corrupt_next) {
            // Test hook: damage the payload after the CRC was computed, exactly like a bad wire.
            if (wire.size() > kFrameHeaderBytes) s.buf[wire.size() - 1] ^= 0x80u;
            corrupt_next = false;
        }
        const uint64_t value = ++ticket_seq;
        s.busy = true;
        s.ticket = value;
        tickets[value] = {WaitStatus{Completion::Pending, {}}, Clock::now()};
        seq_ticket[f.seq] = value;
        ++in_flight;
        ++stats.frames_sent;
        stats.bytes_sent += f.payload.size();
        roce::SendWr wr;
        wr.op = roce::WrOp::Send;
        wr.sge = {reinterpret_cast<uint64_t>(s.buf), static_cast<uint32_t>(wire.size()), s.mr.lkey};
        wr.wr_id = kTxBase + slot;
        std::string why;
        if (!verbs->post_send(qp, wr, &why)) {
            // ENOMEM means the send queue is full: nothing was posted, so report Busy and unwind.
            s.busy = false;
            tickets.erase(value);
            seq_ticket.erase(f.seq);
            --in_flight;
            --stats.frames_sent;
            stats.bytes_sent -= f.payload.size();
            ++stats.sends_rejected;
            return {{}, {ErrorCode::Busy, "post_send: " + why}};
        }
        return {Ticket{value, issuer}, {}};
    }

    Submission write_remote(uint64_t remote_handle, uint64_t remote_offset, uint64_t local_handle,
                            uint64_t local_offset, uint64_t bytes) {
        std::lock_guard<std::mutex> lk(mu);
        if (bytes == 0) return {{}, {ErrorCode::InvalidInput, "zero-byte copy"}};
        if (!up || down) {
            ++stats.sends_rejected;
            return {{}, {ErrorCode::Busy, down ? "link is down" : "link is not connected"}};
        }
        const auto pr = peer_mr.find(remote_handle);
        if (pr == peer_mr.end())
            return {{}, {ErrorCode::InvalidInput, "destination handle is not registered on the peer"}};
        const auto lr = reg_mr.find(local_handle);
        if (lr == reg_mr.end()) return {{}, {ErrorCode::InvalidInput, "source handle is not registered"}};
        if (remote_offset > pr->second.bytes || bytes > pr->second.bytes - remote_offset)
            return {{}, {ErrorCode::InvalidInput, "destination range exceeds the registration"}};
        if (local_offset > lr->second.bytes || bytes > lr->second.bytes - local_offset)
            return {{}, {ErrorCode::InvalidInput, "source range exceeds the registration"}};
        const auto lm = source_mr_locked(local_handle);
        if (lm == nullptr) return {{}, {ErrorCode::InvalidInput, "source handle has no memory registration"}};
        const uint64_t value = ++ticket_seq;
        const uint64_t id = kWrBase + ++write_seq;
        tickets[value] = {WaitStatus{Completion::Pending, {}}, Clock::now()};
        write_ticket[id] = value;
        roce::SendWr wr;
        wr.op = roce::WrOp::Write;
        wr.sge = {reinterpret_cast<uint64_t>(lm->ptr) + local_offset, static_cast<uint32_t>(bytes), lm->handle.lkey};
        wr.remote_addr = pr->second.addr + remote_offset;
        wr.rkey = pr->second.rkey;
        wr.wr_id = id;
        std::string why;
        if (!verbs->post_send(qp, wr, &why)) {
            tickets.erase(value);
            write_ticket.erase(id);
            ++stats.sends_rejected;
            return {{}, {ErrorCode::Busy, "post_send(WRITE): " + why}};
        }
        return {Ticket{value, issuer}, {}};
    }

    const MrEntry* source_mr_locked(uint64_t handle) const {
        const auto it = regs.find(handle);
        if (it == regs.end()) return nullptr;
        const auto key =
            std::make_pair(reinterpret_cast<uint64_t>(it->second.ptr), static_cast<uint64_t>(it->second.bytes));
        const auto hit = mr_index.find(key);
        return hit == mr_index.end() ? nullptr : &mrs[hit->second];
    }
};

RoceTransport::RoceTransport(RoceConfig cfg) : cfg_(std::move(cfg)), impl_(std::make_unique<Impl>(cfg_)) {}

RoceTransport::~RoceTransport() = default;

status::Error RoceTransport::start() {
    return impl_->start();
}

void RoceTransport::stop() {
    impl_->stop();
}

uint16_t RoceTransport::local_port() const {
    return impl_->bound_port;
}

Capabilities RoceTransport::capabilities(int32_t, int32_t) const {
    // Host buffers only: the device has no peer mapping and no USERPTR staging in this lane.
    return {};
}

bool RoceTransport::connected() const {
    return impl_->up.load() && !impl_->down.load();
}

status::Error RoceTransport::register_buffer(uint64_t handle, void* ptr, uint64_t bytes, DType dtype) {
    if (handle == 0 || ptr == nullptr || bytes == 0) return {status::ErrorCode::InvalidInput, "invalid registration"};
    if (!detail::dtype_valid(dtype)) return {status::ErrorCode::InvalidInput, "invalid registration dtype"};
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->up) return {status::ErrorCode::Busy, "registrations must precede start()"};
    impl_->regs[handle] = detail::Reg{ptr, bytes, dtype};
    return {};
}

void RoceTransport::corrupt_next_frame_for_test() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->corrupt_next = true;
}

LinkStats RoceTransport::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->stats;
}

RoceStats RoceTransport::roce_stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->rstats;
}

Submission RoceTransport::send(Frame frame) {
    return impl_->send(std::move(frame));
}

Submission RoceTransport::write_remote(uint64_t remote_handle, uint64_t remote_offset, uint64_t local_handle,
                                       uint64_t local_offset, uint64_t bytes) {
    return impl_->write_remote(remote_handle, remote_offset, local_handle, local_offset, bytes);
}

WaitStatus RoceTransport::wait(Ticket ticket, Timeout timeout) {
    using status::ErrorCode;
    if (timeout < Timeout::zero()) return {Completion::Failed, {ErrorCode::InvalidInput, "negative timeout"}};
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (ticket.issuer != impl_->issuer)
            return {Completion::Failed, {ErrorCode::InvalidInput, "ticket from another transport instance"}};
        if (ticket.value == 0) return {Completion::Failed, {ErrorCode::InvalidInput, "invalid ticket"}};
        if (impl_->tickets.find(ticket.value) == impl_->tickets.end())
            return {Completion::Failed, {ErrorCode::InvalidInput, "unknown or expired ticket"}};
    }
    // wait() drives progress: an RDMA completion lands in the CQ, so reaping it here (not only on
    // the 1 ms progress thread) keeps a single WRITE inside the microsecond budget.
    const bool forever = timeout == Timeout::max();
    const auto deadline = forever ? Clock::time_point::max() : Clock::now() + timeout;
    std::unique_lock<std::mutex> lk(impl_->mu);
    const auto it = impl_->tickets.find(ticket.value);
    const auto done = [&] { return it->second.status.completion != Completion::Pending; };
    for (;;) {
        if (done()) return it->second.status;
        if (!forever && Clock::now() >= deadline) {
            ++impl_->stats.timeouts;
            return {Completion::Pending, {ErrorCode::Timeout, "wait timed out"}};
        }
        lk.unlock();
        impl_->drain_cq();
        lk.lock();
        if (done()) return it->second.status;
        const auto slice = std::chrono::microseconds(50);
        if (forever) {
            impl_->cv.wait_for(lk, slice);
        } else {
            impl_->cv.wait_until(lk, std::min(deadline, Clock::now() + slice));
        }
    }
}

WaitStatus RoceTransport::poll(Frame& out, Timeout timeout) {
    using status::ErrorCode;
    if (timeout < Timeout::zero()) return {Completion::Failed, {ErrorCode::InvalidInput, "negative timeout"}};
    std::unique_lock<std::mutex> lk(impl_->mu);
    const auto ready = [&] { return !impl_->inbound.empty(); };
    if (timeout == Timeout::max()) {
        impl_->cv.wait(lk, ready);
    } else if (!impl_->cv.wait_until(lk, Clock::now() + timeout, ready)) {
        ++impl_->stats.timeouts;
        return {Completion::Pending, {ErrorCode::Timeout, "poll timed out"}};
    }
    out = std::move(impl_->inbound.front());
    impl_->inbound.pop_front();
    return {Completion::Complete, {}};
}

Submission RoceTransport::submit(const Operation& op) {
    using status::ErrorCode;
    if (std::get_if<AllReduce>(&op) != nullptr)
        return {{}, {ErrorCode::Unsupported, "the RoCE link has no collective path; use write_remote()"}};
    const Copy& c = std::get<Copy>(op);
    const bool remote = c.destination_rank != c.source_rank;
    std::unique_lock<std::mutex> lk(impl_->mu);
    detail::CopyPlan plan;
    const auto checked = detail::check_copy(c, remote, impl_->regs, impl_->peer_regs, plan);
    if (checked) return {{}, checked};
    if (!remote) {
        std::memcpy(static_cast<uint8_t*>(const_cast<detail::Reg*>(plan.dst)->ptr) + c.destination_offset_bytes,
                    static_cast<const uint8_t*>(plan.src->ptr) + c.source_offset_bytes, c.bytes);
        const uint64_t value = ++impl_->ticket_seq;
        impl_->tickets[value] = {WaitStatus{Completion::Complete, {}}, Clock::now()};
        return {Ticket{value, impl_->issuer}, {}};
    }
    lk.unlock();
    // One-sided: the peer's HCA writes straight into its registered buffer, no staging frame.
    return impl_->write_remote(c.destination.address, c.destination_offset_bytes, c.source.address,
                               c.source_offset_bytes, c.bytes);
}

} // namespace vegajet::transport::pp
