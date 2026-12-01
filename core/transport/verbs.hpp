// SPDX-License-Identifier: AGPL-3.0-only
// RoCEv2 data plane behind an injectable verbs interface (VJ-401).
//
// Why an interface instead of <infiniband/verbs.h>: VegaJet must build on hosts that have no
// rdma-core headers installed (every CPU-only CI image does), and the transport has to be
// testable without a NIC. So the handful of libibverbs entry points the transport uses are
// resolved at run time with dlopen("libibverbs.so.1") -- libibverbs is always present on a host
// that has an RDMA device -- and the ABI structs are declared locally in verbs.cpp from
// rdma-core 34 (the version of the installed soname); whenever <infiniband/verbs.h> is available
// verbs.cpp compile-asserts that the local declarations still match it byte for byte.
//
// Everything above that boundary (this header) is VegaJet's own POD vocabulary, so a fake verbs
// backend implements the same interface in-process: that is what the conformance suite runs on.
// Handles are opaque non-negative ints owned by the backend; 0 is never a valid handle.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vegajet::transport::roce {

using Gid = std::array<uint8_t, 16>; // RoCEv2 GID as 16 raw bytes (an IPv4-mapped IPv6 address)

enum class QpState : uint8_t { Reset = 0, Init = 1, Rtr = 2, Rts = 3, Error = 4 };
const char* qp_state_name(QpState s);

enum class WrOp : uint8_t { Send = 0, Write = 1 }; // Reliable-connected SEND / RDMA WRITE

struct DeviceInfo {
    std::string name;
    uint8_t port_count = 1;
    uint32_t active_mtu = 1024; // bytes; the largest payload unit the port negotiated
    uint8_t active_port = 1;
    uint8_t link_layer = 2; // 2 = Ethernet (RoCE); 1 = InfiniBand
    uint32_t gid_count = 1; // entries in the port GID table
};

struct QpInfo {
    uint32_t qpn = 0;    // queue pair number, unique on the device
    uint32_t psn = 0;    // starting packet sequence number
    Gid gid{};           // RoCEv2 GID the peer must target
    uint8_t port = 1;    // HCA port
    uint32_t mtu = 1024; // path MTU both sides agreed on, bytes
    uint32_t traffic_class = 0;
};

struct QpParams {
    uint32_t send_wr = 64; // send queue depth
    uint32_t recv_wr = 64; // receive queue depth (posted RECVs)
    uint32_t max_send_sge = 1;
    uint32_t max_recv_sge = 1;
    uint32_t gid_index = 0; // local GID table entry used as the source GID
};

struct MrHandle {
    uint32_t lkey = 0; // local key, valid for WRs this process posts
    uint32_t rkey = 0; // remote key, valid for the peer's RDMA WRITE
};

struct Sge {
    uint64_t addr = 0;
    uint32_t length = 0;
    uint32_t lkey = 0;
};

struct SendWr {
    WrOp op = WrOp::Send;
    Sge sge;
    uint64_t remote_addr = 0; // Write only
    uint32_t rkey = 0;        // Write only
    uint64_t wr_id = 0;       // echoed in the completion
};

struct RecvWr {
    Sge sge;
    uint64_t wr_id = 0;
};

struct Wc {
    uint64_t wr_id = 0;
    uint32_t bytes = 0; // payload length for a SEND completion, 0 for a WRITE
    bool ok = false;
    int status = 0; // provider status; 0 = success, 9 = RNR retry exhausted
    bool is_recv = false;
};

// Injected verbs. Every call returns false and fills `err` on refusal; the transport turns that
// into a VJ-E refusal or an InvalidInput ticket, never into an exception.
class Verbs {
  public:
    virtual ~Verbs() = default;
    virtual const char* name() const = 0; // "ibverbs" or a fake backend name

    virtual std::vector<std::string> list_devices(std::string* err) = 0;
    virtual bool query_device(const std::string& device, DeviceInfo* out, std::string* err) = 0;
    virtual bool open(const std::string& device, int* ctx, std::string* err) = 0;
    virtual void close(int ctx) = 0;
    // `index` is the GID table entry; the type tells v1 from v2 (2 = RoCEv2).
    virtual bool query_gid(int ctx, uint8_t port, uint32_t index, Gid* gid, uint32_t* gid_type, std::string* err) = 0;

    virtual bool alloc_pd(int ctx, int* pd, std::string* err) = 0;
    virtual void dealloc_pd(int pd) = 0;
    virtual bool create_cq(int ctx, uint32_t depth, int* cq, std::string* err) = 0;
    virtual void destroy_cq(int cq) = 0;
    virtual bool create_qp(int pd, int cq, const QpParams& params, int* qp, std::string* err) = 0;
    virtual void destroy_qp(int qp) = 0;
    // Drives the state machine one legal transition at a time: INIT -> RTR -> RTS.
    virtual bool modify_qp(int qp, QpState to, const QpInfo& peer, std::string* err) = 0;
    virtual QpState qp_state(int qp) const = 0;
    virtual bool query_qp(int qp, QpInfo* out, std::string* err) = 0;

    virtual bool reg_mr(int pd, void* address, size_t bytes, MrHandle* out, int* mr, std::string* err) = 0;
    virtual void dereg_mr(int mr) = 0;

    virtual bool post_send(int qp, const SendWr& wr, std::string* err) = 0;
    virtual bool post_recv(int qp, const RecvWr& wr, std::string* err) = 0;
    // Returns the number of completions written, 0 when the CQ is empty, <0 on error.
    virtual int poll_cq(int cq, Wc* out, int max) = 0;
};

// dlopen("libibverbs.so.1"); nullptr when the library or a required symbol is missing (`err` says which).
std::shared_ptr<Verbs> system_verbs(std::string* err);

} // namespace vegajet::transport::roce
