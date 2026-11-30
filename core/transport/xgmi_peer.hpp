// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/transport/xgmi_topology.hpp"
#include "vegajet/transport.hpp"
#include <map>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <optional>
#include <vector>

namespace vegajet::transport::xgmi {
// Local injectable seam; unify with VJ-211's KfdOps when integrating branches.
// IDs are KFD GPU IDs, not ordinals. map reports the successfully mapped PREFIX,
// including on failure. All callbacks return/throw only after accesses quiesce;
// copy/add success includes destination visibility. Never CPU-dereference a GPU VA.
class KfdOps {
public:
    virtual ~KfdOps() = default;
    virtual status::Error map(uint64_t handle, const std::vector<uint32_t>& ids, size_t& n_success) = 0;
    virtual status::Error unmap(uint64_t handle, const std::vector<uint32_t>& ids) = 0;
    virtual status::Error copy(const Copy& copy) = 0;
    virtual status::Error add(const DeviceBuffer& source, const DeviceBuffer& destination,
                              uint64_t offset_bytes, uint64_t count_elements) = 0;
};
struct Region {
    DeviceBuffer payload, scratch; // Distinct allocations, scratch >= payload bytes.
    uint64_t payload_handle = 0, scratch_handle = 0; // Borrowed KFD allocation handles.
};
class PeerTransport;
class PeerGroup : public std::enable_shared_from_this<PeerGroup> {
public:
    // Explicit Xgmi or Bar0P2p only; requires the corresponding topology cycle.
    PeerGroup(Topology topology, Kind selection, std::vector<Region> regions, KfdOps& ops);
    ~PeerGroup();
    std::unique_ptr<PeerTransport> rank(size_t ordinal);
    status::Error close(); // Busy until drained; report/retry unmap failures before releasing allocations.
private:
    friend class PeerTransport;
    struct Work {
        Operation operation;
        WaitStatus result;
    };
    struct Mapping { uint64_t handle; std::vector<uint32_t> ids; };
    struct Action { Copy copy; bool reduce = false; uint64_t count = 0; };
    Topology topology_;
    Kind selection_;
    std::vector<Region> regions_;
    KfdOps& ops_;
    std::vector<size_t> ring_;
    std::vector<Mapping> mappings_;
    std::vector<bool> issued_;
    std::vector<std::optional<AllReduce>> collective_;
    std::vector<Work*> collective_work_;
    std::vector<Action> actions_;
    size_t action_ = 0, pending_copies_ = 0;
    bool closing_ = false, closed_ = false;
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    status::Error validate(const Operation&, size_t rank) const;
    void schedule();
    void progress(Timeout timeout);
};
class PeerTransport final : public Transport {
public:
    Kind kind() const override;
    size_t rank_count() const override;
    Capabilities capabilities(int32_t source, int32_t destination) const override;
    Submission submit(const Operation& operation) override;
    WaitStatus wait(Ticket ticket, Timeout timeout) override;
private:
    friend class PeerGroup;
    PeerTransport(std::shared_ptr<PeerGroup> group, size_t ordinal);
    std::shared_ptr<PeerGroup> group_;
    size_t ordinal_;
    uint64_t issuer_, next_ = 1;
    std::map<uint64_t, PeerGroup::Work> work_;
};
} // namespace vegajet::transport::xgmi
