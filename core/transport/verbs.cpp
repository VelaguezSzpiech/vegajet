// SPDX-License-Identifier: AGPL-3.0-only
// System verbs backend: dlopen("libibverbs.so.1") and a minimal local copy of the rdma-core 34
// ABI structs the transport touches. No rdma-core headers are needed to build.
//
// The declarations below are transcribed from rdma-core v34.0 libibverbs/verbs.h (the soname
// installed on the rigs is libibverbs.so.1.14.50 -> v34). Field order, widths and padding are the
// ABI: an RDMA provider reads these structs. When <infiniband/verbs.h> *is* available, the
// static_asserts at the end of this file prove the copy still matches the header it mirrors, so a
// distro that bumps the ABI fails to compile instead of corrupting a completion queue at run time.
#include "core/transport/verbs.hpp"

#include <arpa/inet.h>
#include <dlfcn.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace vegajet::transport::roce {
namespace {

namespace abi {
// Opaque provider objects: only ever handled as pointers.
struct device;
struct cq;
struct qp;

// rdma-core 34 makes the fast-path verbs (post_send/post_recv/poll_cq) static inline in verbs.h:
// they call through context->ops. They are therefore NOT exported symbols and cannot be dlsym'ed;
// the provider dispatch table is mirrored here in its published order (32 pointers).
struct context_ops {
    void* pad_before[11]; // _compat_query_device .. _compat_create_cq
    int (*poll_cq)(struct cq* q, int num_entries, struct wc* entries);
    void* pad_middle[13]; // req_notify_cq .. _compat_destroy_qp
    int (*post_send)(struct qp* q, struct send_wr* wr, struct send_wr** bad_wr);
    int (*post_recv)(struct qp* q, struct recv_wr* wr, struct recv_wr** bad_wr);
    void* pad_after[5]; // _compat_create_ah .. _compat_async_event
};

struct context {
    device* dev;
    context_ops ops;
};
struct pd;
struct srq;
struct comp_channel;

union gid {
    uint8_t raw[16];
    struct {
        uint64_t subnet_prefix;
        uint64_t interface_id;
    } global;
};

struct global_route {
    gid dgid;
    uint32_t flow_label;
    uint8_t sgid_index;
    uint8_t hop_limit;
    uint8_t traffic_class;
};

struct ah_attr {
    global_route grh;
    uint16_t dlid;
    uint8_t sl;
    uint8_t src_path_bits;
    uint8_t static_rate;
    uint8_t is_global;
    uint8_t port_num;
};

struct port_attr {
    int state;
    int max_mtu;
    int active_mtu;
    int gid_tbl_len;
    uint32_t port_cap_flags;
    uint32_t max_msg_sz;
    uint32_t bad_pkey_cntr;
    uint32_t qkey_viol_cntr;
    uint16_t pkey_tbl_len;
    uint16_t lid;
    uint16_t sm_lid;
    uint8_t lmc;
    uint8_t max_vl_num;
    uint8_t sm_sl;
    uint8_t subnet_timeout;
    uint8_t init_type_reply;
    uint8_t active_width;
    uint8_t active_speed;
    uint8_t phys_state;
    uint8_t link_layer;
    uint8_t flags;
    uint16_t port_cap_flags2;
};

struct qp_cap {
    uint32_t max_send_wr;
    uint32_t max_recv_wr;
    uint32_t max_send_sge;
    uint32_t max_recv_sge;
    uint32_t max_inline_data;
};

struct qp_init_attr {
    void* qp_context;
    cq* send_cq;
    cq* recv_cq;
    struct srq* srq;
    qp_cap cap;
    int qp_type;
    int sq_sig_all;
};

struct qp_attr {
    int qp_state;
    int cur_qp_state;
    int path_mtu;
    int path_mig_state;
    uint32_t qkey;
    uint32_t rq_psn;
    uint32_t sq_psn;
    uint32_t dest_qp_num;
    unsigned int qp_access_flags;
    qp_cap cap;
    struct ah_attr ah_attr;
    struct ah_attr alt_ah_attr;
    uint16_t pkey_index;
    uint16_t alt_pkey_index;
    uint8_t en_sqd_async_notify;
    uint8_t sq_draining;
    uint8_t max_rd_atomic;
    uint8_t max_dest_rd_atomic;
    uint8_t min_rnr_timer;
    uint8_t port_num;
    uint8_t timeout;
    uint8_t retry_cnt;
    uint8_t rnr_retry;
    uint8_t alt_port_num;
    uint8_t alt_timeout;
    uint32_t rate_limit;
};

// Fully declared: ibv_mr is a plain public struct (no mutex), and the transport reads lkey/rkey.
struct mr {
    context* ctx;
    pd* pdn;
    void* addr;
    size_t length;
    uint32_t handle;
    uint32_t lkey;
    uint32_t rkey;
};

// ibv_qp embeds a pthread mutex/cond after its public fields, so only the documented leading
// layout is mirrored; qpn_of() reads it with memcpy to stay clear of aliasing rules.
struct qp_prefix {
    context* ctx;
    void* qp_context;
    pd* pdn;
    cq* send_cq;
    cq* recv_cq;
    struct srq* srq;
    uint32_t handle;
    uint32_t qp_num;
};

struct sge {
    uint64_t addr;
    uint32_t length;
    uint32_t lkey;
};

struct send_wr {
    uint64_t wr_id;
    send_wr* next;
    sge* sg_list;
    int num_sge;
    int opcode;
    unsigned int send_flags;
    union {
        uint32_t imm_data;
        uint32_t invalidate_rkey;
    };
    union {
        struct {
            uint64_t remote_addr;
            uint32_t rkey;
        } rdma;
        struct {
            uint64_t remote_addr;
            uint64_t compare_add;
            uint64_t swap;
            uint32_t rkey;
        } atomic;
        struct {
            void* ah;
            uint32_t remote_qpn;
            uint32_t remote_qkey;
        } ud;
    } wr;
    union {
        struct {
            uint32_t remote_srqn;
        } xrc;
    } qp_type;
    union {
        struct {
            void* mw;
            uint32_t rkey;
            struct {
                struct mr* mr;
                uint64_t addr;
                uint64_t length;
                unsigned int mw_access_flags;
            } bind_info;
        } bind_mw;
        struct {
            void* hdr;
            uint16_t hdr_sz;
            uint16_t mss;
        } tso;
    };
};

struct recv_wr {
    uint64_t wr_id;
    recv_wr* next;
    sge* sg_list;
    int num_sge;
};

struct wc {
    uint64_t wr_id;
    int status;
    int opcode;
    uint32_t vendor_err;
    uint32_t byte_len;
    union {
        uint32_t imm_data;
        uint32_t invalidated_rkey;
    };
    uint32_t qp_num;
    uint32_t src_qp;
    unsigned int wc_flags;
    uint16_t pkey_index;
    uint16_t slid;
    uint8_t sl;
    uint8_t dlid_path_bits;
};

// Enum values this file needs (rdma-core v34).
constexpr int kQpReset = 0, kQpInit = 1, kQpRtr = 2, kQpRts = 3;
constexpr int kQptRc = 2;
constexpr int kAccessLocalWrite = 1, kAccessRemoteWrite = 2, kAccessRemoteRead = 4;
constexpr int kMtu256 = 1, kMtu512 = 2, kMtu1024 = 3, kMtu2048 = 4, kMtu4096 = 5;
constexpr int kLinkLayerEthernet = 2;
constexpr int kWrRdmaWrite = 0, kWrSend = 2;
constexpr unsigned kSendSignaled = 1u << 1;
constexpr int kQpMaskState = 1 << 0, kQpMaskAccessFlags = 1 << 3, kQpMaskPkeyIndex = 1 << 4, kQpMaskPort = 1 << 5,
              kQpMaskAv = 1 << 7, kQpMaskPathMtu = 1 << 8, kQpMaskTimeout = 1 << 9, kQpMaskRetryCnt = 1 << 10,
              kQpMaskRnrRetry = 1 << 11, kQpMaskRqPsn = 1 << 12, kQpMaskMaxQpRdAtomic = 1 << 13,
              kQpMaskMinRnrTimer = 1 << 15, kQpMaskSqPsn = 1 << 16, kQpMaskMaxDestRdAtomic = 1 << 17,
              kQpMaskDestQpn = 1 << 20;
constexpr int kWcRecv = 1 << 7; // IBV_WC_RECV; WC opcodes below it are send completions
} // namespace abi

uint32_t qpn_of(const abi::qp* q) {
    uint32_t qpn = 0;
    std::memcpy(&qpn, reinterpret_cast<const uint8_t*>(q) + offsetof(abi::qp_prefix, qp_num), sizeof qpn);
    return qpn;
}

abi::context* cq_context(const abi::cq* cq) {
    void* p = nullptr;
    std::memcpy(&p, cq, sizeof p); // ibv_cq starts with ibv_context*
    return static_cast<abi::context*>(p);
}

abi::context* qp_context(const abi::qp* qp) {
    void* p = nullptr;
    std::memcpy(&p, qp, sizeof p); // ibv_qp starts with ibv_context*
    return static_cast<abi::context*>(p);
}

uint32_t mtu_code(uint32_t bytes) {
    switch (bytes) {
    case 256:
        return abi::kMtu256;
    case 512:
        return abi::kMtu512;
    case 1024:
        return abi::kMtu1024;
    case 2048:
        return abi::kMtu2048;
    case 4096:
        return abi::kMtu4096;
    default:
        return 0;
    }
}

uint32_t mtu_bytes(int code) {
    switch (code) {
    case abi::kMtu256:
        return 256;
    case abi::kMtu512:
        return 512;
    case abi::kMtu1024:
        return 1024;
    case abi::kMtu2048:
        return 2048;
    case abi::kMtu4096:
        return 4096;
    default:
        return 0;
    }
}

// Handles handed to the rest of the engine are small ints; the pointers stay in these tables so a
// 64-bit pointer never has to fit in an int.
template <class T> struct Table {
    std::vector<T*> items;
    int add(T* p) {
        items.push_back(p);
        return static_cast<int>(items.size()); // 1-based: 0 is never a valid handle
    }
    T* get(int h) const {
        if (h <= 0 || static_cast<size_t>(h) > items.size()) return nullptr;
        return items[static_cast<size_t>(h) - 1];
    }
};

struct QpBox {
    abi::qp* obj = nullptr;
    uint32_t qpn = 0;
    uint32_t psn = 0;
    uint32_t mtu = 1024;
    uint8_t port = 1;
    uint32_t gid_index = 0;
    Gid gid{};
    QpState state = QpState::Reset;
};

class SystemVerbs final : public Verbs {
  public:
    ~SystemVerbs() override { unload(); }

    bool load(std::string* err) {
        lib_ = ::dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
        if (lib_ == nullptr) {
            *err = std::string("dlopen(libibverbs.so.1): ") + ::dlerror();
            return false;
        }
        bool ok = true;
        ok &= sym(get_device_list_, "ibv_get_device_list", err);
        ok &= sym(free_device_list_, "ibv_free_device_list", err);
        ok &= sym(get_device_name_, "ibv_get_device_name", err);
        ok &= sym(open_device_, "ibv_open_device", err);
        ok &= sym(close_device_, "ibv_close_device", err);
        ok &= sym(query_port_, "ibv_query_port", err);
        ok &= sym(query_gid_, "ibv_query_gid", err);
        ok &= sym(alloc_pd_, "ibv_alloc_pd", err);
        ok &= sym(dealloc_pd_, "ibv_dealloc_pd", err);
        ok &= sym(create_cq_, "ibv_create_cq", err);
        ok &= sym(destroy_cq_, "ibv_destroy_cq", err);
        ok &= sym(create_qp_, "ibv_create_qp", err);
        ok &= sym(destroy_qp_, "ibv_destroy_qp", err);
        ok &= sym(modify_qp_, "ibv_modify_qp", err);
        ok &= sym(query_qp_, "ibv_query_qp", err);
        ok &= sym(reg_mr_, "ibv_reg_mr", err);
        ok &= sym(dereg_mr_, "ibv_dereg_mr", err);
        if (!ok) unload();
        return ok;
    }

    const char* name() const override { return "ibverbs"; }

    std::vector<std::string> list_devices(std::string* err) override {
        std::vector<std::string> names;
        int count = 0;
        abi::device** list = get_device_list_(&count);
        if (list == nullptr) {
            *err = std::string("ibv_get_device_list: ") + std::strerror(errno);
            return names;
        }
        for (int i = 0; i < count; ++i)
            names.emplace_back(get_device_name_(list[i]));
        free_device_list_(list);
        return names;
    }

    bool query_device(const std::string& device, DeviceInfo* out, std::string* err) override {
        int ctx = 0;
        if (!open(device, &ctx, err)) return false;
        abi::context* c = ctx_tab_.get(ctx);
        abi::port_attr pa{};
        if (query_port_(c, 1, &pa) != 0) {
            *err = std::string("ibv_query_port: ") + std::strerror(errno);
            close(ctx);
            return false;
        }
        out->name = device;
        out->port_count = 1;
        out->active_port = 1;
        out->active_mtu = mtu_bytes(pa.active_mtu);
        out->link_layer = pa.link_layer;
        out->gid_count = static_cast<uint32_t>(pa.gid_tbl_len);
        close(ctx);
        return true;
    }

    bool open(const std::string& device, int* ctx, std::string* err) override {
        int count = 0;
        abi::device** list = get_device_list_(&count);
        if (list == nullptr) {
            *err = std::string("ibv_get_device_list: ") + std::strerror(errno);
            return false;
        }
        abi::device* found = nullptr;
        for (int i = 0; i < count; ++i)
            if (device == get_device_name_(list[i])) found = list[i];
        abi::context* c = found != nullptr ? open_device_(found) : nullptr;
        free_device_list_(list);
        if (c == nullptr) {
            *err = found == nullptr ? "no RDMA device named " + device
                                    : std::string("ibv_open_device: ") + std::strerror(errno);
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        *ctx = ctx_tab_.add(c);
        return true;
    }

    void close(int ctx) override {
        abi::context* c = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            c = ctx_tab_.get(ctx);
            if (c == nullptr) return;
            ctx_tab_.items[static_cast<size_t>(ctx) - 1] = nullptr;
        }
        close_device_(c);
    }

    bool query_gid(int ctx, uint8_t port, uint32_t index, Gid* gid, uint32_t* gid_type, std::string* err) override {
        abi::context* c = ctx_tab_.get(ctx);
        abi::gid g{};
        if (c == nullptr || query_gid_(c, port, static_cast<int>(index), &g) != 0) {
            *err = std::string("ibv_query_gid: ") + std::strerror(errno);
            return false;
        }
        std::memcpy(gid->data(), g.raw, 16);
        // RoCEv2 GIDs are IPv4-mapped IPv6 addresses (::ffff:a.b.c.d) on an Ethernet port; the
        // libibverbs query does not report the type, so v1 (fe80::/64 link-local) is what is left.
        const bool v4_mapped = gid->at(10) == 0xff && gid->at(11) == 0xff;
        *gid_type = v4_mapped ? 2u : 1u;
        return true;
    }

    bool alloc_pd(int ctx, int* pd, std::string* err) override {
        abi::context* c = ctx_tab_.get(ctx);
        abi::pd* p = c != nullptr ? alloc_pd_(c) : nullptr;
        if (p == nullptr) {
            *err = std::string("ibv_alloc_pd: ") + std::strerror(errno);
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        *pd = pd_tab_.add(p);
        return true;
    }

    void dealloc_pd(int pd) override {
        abi::pd* p = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            p = pd_tab_.get(pd);
            if (p == nullptr) return;
            pd_tab_.items[static_cast<size_t>(pd) - 1] = nullptr;
        }
        dealloc_pd_(p);
    }

    bool create_cq(int ctx, uint32_t depth, int* cq, std::string* err) override {
        abi::context* c = ctx_tab_.get(ctx);
        abi::cq* q = c != nullptr ? create_cq_(c, static_cast<int>(depth), nullptr, nullptr, 0) : nullptr;
        if (q == nullptr) {
            *err = std::string("ibv_create_cq: ") + std::strerror(errno);
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        *cq = cq_tab_.add(q);
        return true;
    }

    void destroy_cq(int cq) override {
        abi::cq* q = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            q = cq_tab_.get(cq);
            if (q == nullptr) return;
            cq_tab_.items[static_cast<size_t>(cq) - 1] = nullptr;
        }
        destroy_cq_(q);
    }

    bool create_qp(int pd, int cq, const QpParams& params, int* qp, std::string* err) override {
        abi::pd* p = pd_tab_.get(pd);
        abi::cq* q = cq_tab_.get(cq);
        if (p == nullptr || q == nullptr) {
            *err = "create_qp: unknown pd/cq handle";
            return false;
        }
        abi::qp_init_attr attr{};
        attr.send_cq = q;
        attr.recv_cq = q;
        attr.cap.max_send_wr = params.send_wr;
        attr.cap.max_recv_wr = params.recv_wr;
        attr.cap.max_send_sge = params.max_send_sge;
        attr.cap.max_recv_sge = params.max_recv_sge;
        attr.qp_type = abi::kQptRc;
        attr.sq_sig_all = 0;
        abi::qp* qpobj = create_qp_(p, &attr);
        if (qpobj == nullptr) {
            *err = std::string("ibv_create_qp: ") + std::strerror(errno);
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        *qp = qp_tab_.add(qpobj);
        QpBox box;
        box.obj = qpobj;
        box.qpn = qpn_of(qpobj);
        box.psn = 0x1000u + box.qpn;
        box.port = 1;
        box.gid_index = params.gid_index;
        box.state = QpState::Reset;
        qps_.push_back(box);
        return true;
    }

    void destroy_qp(int qp) override {
        abi::qp* q = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            q = qp_tab_.get(qp);
            if (q == nullptr) return;
            qp_tab_.items[static_cast<size_t>(qp) - 1] = nullptr;
            if (static_cast<size_t>(qp) <= qps_.size()) qps_[static_cast<size_t>(qp) - 1].obj = nullptr;
        }
        destroy_qp_(q);
    }

    bool modify_qp(int qp, QpState to, const QpInfo& peer, std::string* err) override {
        abi::qp* q = qp_tab_.get(qp);
        if (q == nullptr) {
            *err = "modify_qp: unknown qp handle";
            return false;
        }
        abi::qp_attr attr{};
        int mask = 0;
        switch (to) {
        case QpState::Init:
            attr.qp_state = abi::kQpInit;
            attr.pkey_index = 0;
            attr.port_num = peer.port;
            attr.qp_access_flags = abi::kAccessLocalWrite | abi::kAccessRemoteWrite | abi::kAccessRemoteRead;
            mask = abi::kQpMaskState | abi::kQpMaskPkeyIndex | abi::kQpMaskPort | abi::kQpMaskAccessFlags;
            break;
        case QpState::Rtr: {
            const uint32_t code = mtu_code(peer.mtu);
            if (code == 0) {
                *err = "modify_qp: unsupported path MTU " + std::to_string(peer.mtu);
                return false;
            }
            attr.qp_state = abi::kQpRtr;
            attr.path_mtu = static_cast<int>(code);
            attr.dest_qp_num = peer.qpn;
            attr.rq_psn = peer.psn;
            attr.max_dest_rd_atomic = 1;
            attr.min_rnr_timer = 12;
            attr.ah_attr.is_global = 1;
            attr.ah_attr.port_num = peer.port;
            attr.ah_attr.grh.dgid = {};
            std::memcpy(attr.ah_attr.grh.dgid.raw, peer.gid.data(), 16);
            attr.ah_attr.grh.flow_label = 0;
            attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(local_gid_index(qp));
            attr.ah_attr.grh.hop_limit = 64;
            attr.ah_attr.grh.traffic_class = static_cast<uint8_t>(peer.traffic_class);
            mask = abi::kQpMaskState | abi::kQpMaskPathMtu | abi::kQpMaskDestQpn | abi::kQpMaskRqPsn | abi::kQpMaskAv |
                   abi::kQpMaskMaxDestRdAtomic | abi::kQpMaskMinRnrTimer;
            break;
        }
        case QpState::Rts:
            attr.qp_state = abi::kQpRts;
            attr.timeout = 14;
            attr.retry_cnt = 7;
            attr.rnr_retry = 7;
            attr.sq_psn = local_psn(qp);
            attr.max_rd_atomic = 1;
            mask = abi::kQpMaskState | abi::kQpMaskTimeout | abi::kQpMaskRetryCnt | abi::kQpMaskRnrRetry |
                   abi::kQpMaskSqPsn | abi::kQpMaskMaxQpRdAtomic;
            break;
        case QpState::Reset:
            attr.qp_state = abi::kQpReset;
            mask = abi::kQpMaskState;
            break;
        case QpState::Error:
        default:
            *err = "modify_qp: the transport only drives INIT -> RTR -> RTS";
            return false;
        }
        if (modify_qp_(q, &attr, mask) != 0) {
            *err = std::string("ibv_modify_qp(") + qp_state_name(to) + "): " + std::strerror(errno);
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (static_cast<size_t>(qp) <= qps_.size()) qps_[static_cast<size_t>(qp) - 1].state = to;
        return true;
    }

    QpState qp_state(int qp) const override {
        std::lock_guard<std::mutex> lk(mu_);
        if (qp <= 0 || static_cast<size_t>(qp) > qps_.size()) return QpState::Error;
        return qps_[static_cast<size_t>(qp) - 1].state;
    }

    bool query_qp(int qp, QpInfo* out, std::string* err) override {
        abi::qp* q = qp_tab_.get(qp);
        if (q == nullptr) {
            *err = "query_qp: unknown qp handle";
            return false;
        }
        abi::qp_attr attr{};
        abi::qp_init_attr init{};
        if (query_qp_(q, &attr, abi::kQpMaskState | abi::kQpMaskPathMtu, &init) != 0) {
            *err = std::string("ibv_query_qp: ") + std::strerror(errno);
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (static_cast<size_t>(qp) > qps_.size()) {
            *err = "query_qp: stale qp handle";
            return false;
        }
        const QpBox& box = qps_[static_cast<size_t>(qp) - 1];
        out->qpn = qpn_of(q);
        out->psn = box.psn;
        out->port = box.port;
        out->mtu = mtu_bytes(attr.path_mtu);
        out->gid = box.gid;
        out->traffic_class = 0;
        return true;
    }

    bool reg_mr(int pd, void* address, size_t bytes, MrHandle* out, int* mr, std::string* err) override {
        abi::pd* p = pd_tab_.get(pd);
        const int access = abi::kAccessLocalWrite | abi::kAccessRemoteWrite | abi::kAccessRemoteRead;
        abi::mr* m = p != nullptr ? reg_mr_(p, address, bytes, access) : nullptr;
        if (m == nullptr) {
            *err = std::string("ibv_reg_mr: ") + std::strerror(errno);
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        *mr = mr_tab_.add(m);
        out->lkey = m->lkey;
        out->rkey = m->rkey;
        return true;
    }

    void dereg_mr(int mr) override {
        abi::mr* m = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            m = mr_tab_.get(mr);
            if (m == nullptr) return;
            mr_tab_.items[static_cast<size_t>(mr) - 1] = nullptr;
        }
        dereg_mr_(m);
    }

    bool post_send(int qp, const SendWr& wr, std::string* err) override {
        abi::qp* q = qp_tab_.get(qp);
        if (q == nullptr) {
            *err = "post_send: unknown qp handle";
            return false;
        }
        abi::sge sge{wr.sge.addr, wr.sge.length, wr.sge.lkey};
        abi::send_wr w{};
        w.wr_id = wr.wr_id;
        w.sg_list = &sge;
        w.num_sge = wr.sge.length > 0 ? 1 : 0;
        w.opcode = wr.op == WrOp::Write ? abi::kWrRdmaWrite : abi::kWrSend;
        w.send_flags = abi::kSendSignaled;
        w.wr.rdma.remote_addr = wr.remote_addr;
        w.wr.rdma.rkey = wr.rkey;
        abi::send_wr* bad = nullptr;
        if (post_send_via_ops(q, &w, &bad) != 0) {
            *err = std::string("ibv_post_send: ") + std::strerror(errno);
            return false;
        }
        return true;
    }

    bool post_recv(int qp, const RecvWr& wr, std::string* err) override {
        abi::qp* q = qp_tab_.get(qp);
        if (q == nullptr) {
            *err = "post_recv: unknown qp handle";
            return false;
        }
        abi::sge sge{wr.sge.addr, wr.sge.length, wr.sge.lkey};
        abi::recv_wr w{};
        w.wr_id = wr.wr_id;
        w.sg_list = &sge;
        w.num_sge = 1;
        abi::recv_wr* bad = nullptr;
        if (post_recv_via_ops(q, &w, &bad) != 0) {
            *err = std::string("ibv_post_recv: ") + std::strerror(errno);
            return false;
        }
        return true;
    }

    int poll_cq(int cq, Wc* out, int max) override {
        abi::cq* q = cq_tab_.get(cq);
        if (q == nullptr) return -1;
        std::vector<abi::wc> batch(static_cast<size_t>(std::max(max, 0)));
        const int n = poll_cq_via_ops(q, max, batch.data());
        for (int i = 0; i < n; ++i) {
            out[i].wr_id = batch[static_cast<size_t>(i)].wr_id;
            out[i].bytes = batch[static_cast<size_t>(i)].byte_len;
            out[i].status = batch[static_cast<size_t>(i)].status;
            out[i].ok = batch[static_cast<size_t>(i)].status == 0;
            out[i].is_recv = (batch[static_cast<size_t>(i)].opcode & abi::kWcRecv) != 0;
        }
        return n;
    }

  private:
    static int post_send_via_ops(abi::qp* q, abi::send_wr* wr, abi::send_wr** bad) {
        abi::context* c = qp_context(q);
        return c->ops.post_send != nullptr ? c->ops.post_send(q, wr, bad) : ENOSYS;
    }
    static int post_recv_via_ops(abi::qp* q, abi::recv_wr* wr, abi::recv_wr** bad) {
        abi::context* c = qp_context(q);
        return c->ops.post_recv != nullptr ? c->ops.post_recv(q, wr, bad) : ENOSYS;
    }
    static int poll_cq_via_ops(abi::cq* q, int max, abi::wc* out) {
        abi::context* c = cq_context(q);
        return c->ops.poll_cq != nullptr ? c->ops.poll_cq(q, max, out) : -1;
    }

    template <class Fn> bool sym(Fn& fn, const char* name, std::string* err) {
        fn = reinterpret_cast<Fn>(::dlsym(lib_, name));
        if (fn == nullptr) {
            *err = std::string("dlsym(") + name + "): " + ::dlerror();
            return false;
        }
        return true;
    }

    uint32_t local_gid_index(int qp) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (qp <= 0 || static_cast<size_t>(qp) > qps_.size()) return 0;
        return qps_[static_cast<size_t>(qp) - 1].gid_index;
    }
    uint32_t local_psn(int qp) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (qp <= 0 || static_cast<size_t>(qp) > qps_.size()) return 0;
        return qps_[static_cast<size_t>(qp) - 1].psn;
    }

    void unload() {
        if (lib_ != nullptr) {
            ::dlclose(lib_);
            lib_ = nullptr;
        }
    }

    void* lib_ = nullptr;

    // libibverbs entry points (rdma-core v34 signatures).
    abi::device** (*get_device_list_)(int*) = nullptr;
    void (*free_device_list_)(abi::device**) = nullptr;
    const char* (*get_device_name_)(abi::device*) = nullptr;
    abi::context* (*open_device_)(abi::device*) = nullptr;
    int (*close_device_)(abi::context*) = nullptr;
    int (*query_port_)(abi::context*, uint8_t, abi::port_attr*) = nullptr;
    int (*query_gid_)(abi::context*, uint8_t, int, abi::gid*) = nullptr;
    abi::pd* (*alloc_pd_)(abi::context*) = nullptr;
    int (*dealloc_pd_)(abi::pd*) = nullptr;
    abi::cq* (*create_cq_)(abi::context*, int, void*, abi::comp_channel*, int) = nullptr;
    int (*destroy_cq_)(abi::cq*) = nullptr;
    abi::qp* (*create_qp_)(abi::pd*, abi::qp_init_attr*) = nullptr;
    int (*destroy_qp_)(abi::qp*) = nullptr;
    int (*modify_qp_)(abi::qp*, abi::qp_attr*, int) = nullptr;
    int (*query_qp_)(abi::qp*, abi::qp_attr*, int, abi::qp_init_attr*) = nullptr;
    abi::mr* (*reg_mr_)(abi::pd*, void*, size_t, int) = nullptr;
    int (*dereg_mr_)(abi::mr*) = nullptr;

    mutable std::mutex mu_;
    Table<abi::context> ctx_tab_;
    Table<abi::pd> pd_tab_;
    Table<abi::cq> cq_tab_;
    Table<abi::qp> qp_tab_;
    Table<abi::mr> mr_tab_;
    std::vector<QpBox> qps_;
};

} // namespace

const char* qp_state_name(QpState s) {
    switch (s) {
    case QpState::Reset:
        return "RESET";
    case QpState::Init:
        return "INIT";
    case QpState::Rtr:
        return "RTR";
    case QpState::Rts:
        return "RTS";
    case QpState::Error:
        return "ERROR";
    }
    return "UNKNOWN";
}

std::shared_ptr<Verbs> system_verbs(std::string* err) {
    auto verbs = std::make_shared<SystemVerbs>();
    if (!verbs->load(err)) return nullptr;
    return verbs;
}

} // namespace vegajet::transport::roce

// ABI conformance: only compiled where rdma-core headers exist, so the local copy above can never
// silently drift from the header it mirrors.
#if defined(__has_include)
#if __has_include(<infiniband/verbs.h>)
#include <infiniband/verbs.h>
static_assert(sizeof(vegajet::transport::roce::abi::context_ops) == sizeof(ibv_context_ops), "context_ops ABI");
static_assert(offsetof(vegajet::transport::roce::abi::context, ops) == offsetof(ibv_context, ops),
              "ibv_context.ops offset");
static_assert(sizeof(vegajet::transport::roce::abi::port_attr) == sizeof(ibv_port_attr), "port_attr ABI");
static_assert(sizeof(vegajet::transport::roce::abi::qp_cap) == sizeof(ibv_qp_cap), "qp_cap ABI");
static_assert(sizeof(vegajet::transport::roce::abi::qp_init_attr) == sizeof(ibv_qp_init_attr), "qp_init_attr ABI");
static_assert(sizeof(vegajet::transport::roce::abi::qp_attr) == sizeof(ibv_qp_attr), "qp_attr ABI");
static_assert(offsetof(vegajet::transport::roce::abi::qp_attr, ah_attr) == offsetof(ibv_qp_attr, ah_attr),
              "qp_attr.ah_attr offset");
static_assert(offsetof(vegajet::transport::roce::abi::qp_attr, sq_psn) == offsetof(ibv_qp_attr, sq_psn),
              "qp_attr.sq_psn offset");
static_assert(sizeof(vegajet::transport::roce::abi::send_wr) == sizeof(ibv_send_wr), "send_wr ABI");
static_assert(offsetof(vegajet::transport::roce::abi::send_wr, wr) == offsetof(ibv_send_wr, wr), "send_wr.wr offset");
static_assert(sizeof(vegajet::transport::roce::abi::recv_wr) == sizeof(ibv_recv_wr), "recv_wr ABI");
static_assert(sizeof(vegajet::transport::roce::abi::wc) == sizeof(ibv_wc), "wc ABI");
static_assert(offsetof(vegajet::transport::roce::abi::wc, byte_len) == offsetof(ibv_wc, byte_len),
              "wc.byte_len offset");
static_assert(sizeof(vegajet::transport::roce::abi::mr) == sizeof(ibv_mr), "ibv_mr ABI");
static_assert(offsetof(vegajet::transport::roce::abi::mr, lkey) == offsetof(ibv_mr, lkey), "ibv_mr.lkey offset");
static_assert(offsetof(vegajet::transport::roce::abi::qp_prefix, qp_num) == offsetof(ibv_qp, qp_num),
              "ibv_qp.qp_num offset");
static_assert(sizeof(vegajet::transport::roce::abi::sge) == sizeof(ibv_sge), "ibv_sge ABI");
#endif
#endif
