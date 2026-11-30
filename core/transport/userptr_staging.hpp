// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vegajet/transport.hpp"
#include <array>
#include <map>

namespace vegajet::transport {
// Queue backend must support exact byte copies. Pending retains both addresses;
// terminal poll (including Failed) guarantees quiescence and system visibility.
// Calls must not throw. A failed enqueue must not access either address.
struct CopyEngine {
    virtual ~CopyEngine() = default;
    virtual status::Error enqueue(uint64_t dst, uint64_t src, uint64_t bytes,
                                  DType dtype, uint64_t& token) = 0;
    virtual WaitStatus poll(uint64_t token) = 0;
};
struct KfdOps : CopyEngine {
    virtual int control(unsigned long request, void* args) = 0; // ioctl semantics, errno
    virtual int pin(void* address, size_t bytes) = 0;
    virtual void unpin(void* address, size_t bytes) = 0;
};
#ifndef VEGAJET_CPU_ONLY
// Borrows a /dev/kfd fd from the caller's single-owner runtime. No second open.
// The copy engine must target the same process VM/device and outlive this adapter.
class IoctlKfdOps final : public KfdOps {
public:
    IoctlKfdOps(int fd, CopyEngine& engine) : fd_(fd), engine_(engine) {}
    int control(unsigned long request, void* args) override;
    int pin(void* address, size_t bytes) override;
    void unpin(void* address, size_t bytes) override;
    status::Error enqueue(uint64_t, uint64_t, uint64_t, DType, uint64_t&) override;
    WaitStatus poll(uint64_t token) override;
private:
    int fd_;
    CopyEngine& engine_;
};
#endif
class UserptrStaging final : public Transport {
public:
    struct Config {
        bool enabled = false; // explicit opt-in; no automatic BAR fallback
        int32_t device_index = 0;
        uint32_t gpu_id = 0;
        uint64_t chunk_bytes = 4 * 1024 * 1024;
    };
    UserptrStaging(KfdOps& ops, Config config);
    ~UserptrStaging() override;
    UserptrStaging(const UserptrStaging&) = delete;
    UserptrStaging& operator=(const UserptrStaging&) = delete;
    // init failure still owns partial resources until close succeeds. Retry close
    // after transient unmap/free failures. Never free host pages still registered.
    status::Error initialize();
    status::Error close(); // Busy until active ticket drains
    Kind kind() const override { return Kind::UserptrStaging; }
    size_t rank_count() const override { return 1; }
    Capabilities capabilities(int32_t source, int32_t destination) const override;
    Submission submit(const Operation& operation) override;
    WaitStatus wait(Ticket ticket, Timeout timeout) override;
private:
    struct Slot {
        void* host = nullptr;
        uint64_t handle = 0, token = 0, offset = 0, bytes = 0;
        bool pinned = false, mapped = false, active = false;
    };
    KfdOps& ops_;
    Config config_;
    uint64_t issuer_, sequence_ = 0, current_ = 0, next_offset_ = 0;
    bool ready_ = false;
    std::array<Slot, 2> slots_{};
    Copy copy_{};
    status::Error failure_{};
    std::map<uint64_t, WaitStatus> results_;
    status::Error validate(const Copy&) const;
    void progress();
};
} // namespace vegajet::transport
