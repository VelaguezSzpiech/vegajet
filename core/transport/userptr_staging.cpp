// SPDX-License-Identifier: AGPL-3.0-only
#include "core/transport/userptr_staging.hpp"
#include "core/ggml_types.hpp"
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>

namespace vegajet::transport {
namespace {
using status::Error;
using status::ErrorCode;
Error error(ErrorCode code, const char* text) { return {code, text}; }
Error system_error(const char* operation) {
    return {ErrorCode::ExecutionFailed, std::string(operation) + ": " + std::strerror(errno)};
}
uint64_t issuer() {
    static std::atomic<uint64_t> next{1};
    auto n = next.load();
    for (;;) {
        if (n == std::numeric_limits<uint64_t>::max()) throw std::overflow_error("ticket issuer exhausted");
        if (next.compare_exchange_weak(n, n + 1)) return n;
    }
}
WaitStatus invalid(const char* text) { return {Completion::Failed, error(ErrorCode::InvalidInput, text)}; }
}
#ifndef VEGAJET_CPU_ONLY
int IoctlKfdOps::control(unsigned long request, void* args) {
    int rc;
    do { rc = ::ioctl(fd_, request, args); } while (rc < 0 && errno == EINTR);
    return rc;
}
int IoctlKfdOps::pin(void* p, size_t n) { return ::mlock(p, n); }
void IoctlKfdOps::unpin(void* p, size_t n) { (void)::munlock(p, n); }
Error IoctlKfdOps::enqueue(uint64_t d, uint64_t s, uint64_t n, DType t, uint64_t& token) {
    return engine_.enqueue(d, s, n, t, token);
}
WaitStatus IoctlKfdOps::poll(uint64_t token) { return engine_.poll(token); }
#endif
UserptrStaging::UserptrStaging(KfdOps& ops, Config config)
    : ops_(ops), config_(config), issuer_(issuer()) {}
UserptrStaging::~UserptrStaging() {
    // Contract requires caller to drain. If violated, do not unmap live DMA.
    // Persistent cleanup errors intentionally retain locked pages, rather than UAF.
    (void)close();
}
Error UserptrStaging::initialize() {
    if (ready_) return {};
    if (!config_.enabled) return error(ErrorCode::Unsupported, "USERPTR staging disabled");
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0 || !config_.chunk_bytes || config_.chunk_bytes % static_cast<uint64_t>(page) ||
        config_.chunk_bytes > std::numeric_limits<size_t>::max() || config_.device_index < 0 || !config_.gpu_id)
        return error(ErrorCode::InvalidInput, "invalid device or page-aligned chunk size");
    for (const auto& s : slots_) if (s.host)
        return error(ErrorCode::Busy, "close partial initialization before retry");
    const size_t bytes = static_cast<size_t>(config_.chunk_bytes);
    for (auto& s : slots_) {
        s.host = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (s.host == MAP_FAILED) { s.host = nullptr; auto e = system_error("mmap"); (void)close(); return e; }
        std::memset(s.host, 0, bytes);
        if (ops_.pin(s.host, bytes) != 0) { auto e = system_error("mlock"); (void)close(); return e; }
        s.pinned = true;
        kfd_ioctl_alloc_memory_of_gpu_args a{};
        a.va_addr = reinterpret_cast<uint64_t>(s.host);
        a.mmap_offset = a.va_addr; // USERPTR overload: CPU address, NOT mmap offset
        a.size = bytes;
        a.gpu_id = config_.gpu_id;
        // Payload policy matches existing runtime. No WC or bandwidth claim.
        a.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                  KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        if (ops_.control(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a) != 0) {
            auto e = system_error("USERPTR alloc"); (void)close(); return e;
        }
        s.handle = a.handle;
        kfd_ioctl_map_memory_to_gpu_args m{};
        m.handle = s.handle;
        m.device_ids_array_ptr = reinterpret_cast<uint64_t>(&config_.gpu_id);
        m.n_devices = 1;
        const int rc = ops_.control(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &m);
        s.mapped = m.n_success != 0; // rollback even when ioctl reports failure
        if (rc != 0 || m.n_success != 1) {
            auto e = error(ErrorCode::ExecutionFailed, "USERPTR map failed or incomplete");
            (void)close(); return e;
        }
    }
    ready_ = true;
    return {};
}
Error UserptrStaging::close() {
    if (current_) return error(ErrorCode::Busy, "drain ticket before close");
    ready_ = false;
    Error first;
    for (auto& s : slots_) {
        if (s.mapped) {
            kfd_ioctl_unmap_memory_from_gpu_args u{};
            u.handle = s.handle;
            u.device_ids_array_ptr = reinterpret_cast<uint64_t>(&config_.gpu_id);
            u.n_devices = 1;
            const int rc = ops_.control(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &u);
            // n_success is authoritative even on an ioctl error. Do not retry
            // an already-unmapped device; retain the BO/pin until close retries.
            if (u.n_success == 1) s.mapped = false;
            if (rc != 0 || u.n_success != 1) {
                if (!first) first = error(ErrorCode::ExecutionFailed, "USERPTR unmap failed");
                continue;
            }
        }
        if (s.handle) {
            kfd_ioctl_free_memory_of_gpu_args f{};
            f.handle = s.handle;
            if (ops_.control(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f) != 0) {
                if (!first) first = system_error("USERPTR free");
                continue;
            }
            s.handle = 0;
        }
        if (s.host) {
            if (s.pinned) ops_.unpin(s.host, static_cast<size_t>(config_.chunk_bytes));
            ::munmap(s.host, static_cast<size_t>(config_.chunk_bytes));
            s = Slot{};
        }
    }
    return first;
}
Capabilities UserptrStaging::capabilities(int32_t src, int32_t dst) const {
    const bool pair = (src == host_device && dst == config_.device_index) ||
                      (dst == host_device && src == config_.device_index);
    return {false, ready_ && pair, false};
}
Error UserptrStaging::validate(const Copy& c) const {
    if (c.kind != CopyKind::H2D && c.kind != CopyKind::D2H)
        return error(ErrorCode::Unsupported, "only H2D and D2H supported");
    if (c.source_rank || c.destination_rank) return error(ErrorCode::InvalidInput, "local rank must be zero");
    const bool upload = c.kind == CopyKind::H2D;
    if (c.source.device_index != (upload ? host_device : config_.device_index) ||
        c.destination.device_index != (upload ? config_.device_index : host_device))
        return error(ErrorCode::InvalidInput, "copy residency mismatch");
    if (c.source.dtype != c.destination.dtype) return error(ErrorCode::InvalidInput, "dtype mismatch");
    uint64_t block_bytes = 1;
    switch (c.source.dtype) {
    case DType::F32: case DType::F16: case DType::BF16: case DType::I8: case DType::U8: case DType::U32: break;
    // Explicit mapping: transport DType values are NOT GGML ids.
    case DType::Q8_0: block_bytes = ggml_type_traits(static_cast<uint32_t>(GgmlType::Q8_0)).block_bytes; break;
    case DType::Q4_K: block_bytes = ggml_type_traits(static_cast<uint32_t>(GgmlType::Q4_K)).block_bytes; break;
    case DType::MXFP4: block_bytes = ggml_type_traits(static_cast<uint32_t>(GgmlType::MXFP4)).block_bytes; break;
    case DType::Q4_0: block_bytes = ggml_type_traits(static_cast<uint32_t>(GgmlType::Q4_0)).block_bytes; break;
    default: return error(ErrorCode::Unsupported, "unknown dtype");
    }
    if (c.source.bytes % block_bytes || c.destination.bytes % block_bytes ||
        c.source_offset_bytes % block_bytes || c.destination_offset_bytes % block_bytes || c.bytes % block_bytes)
        return error(ErrorCode::InvalidInput, "packed copy requires complete blocks including metadata");
    auto valid = [](const DeviceBuffer& b, uint64_t off, uint64_t n) {
        return b.address_kind == AddressKind::VirtualAddress && b.address && b.alignment_bytes &&
               !(b.alignment_bytes & (b.alignment_bytes - 1)) && b.address % b.alignment_bytes == 0 &&
               off <= b.bytes && n <= b.bytes - off &&
               b.bytes <= std::numeric_limits<uint64_t>::max() - b.address;
    };
    if (!valid(c.source, c.source_offset_bytes, c.bytes) || !valid(c.destination, c.destination_offset_bytes, c.bytes))
        return error(ErrorCode::InvalidInput, "invalid VA, alignment or copy bounds");
    const auto src = c.source.address + c.source_offset_bytes;
    const auto dst = c.destination.address + c.destination_offset_bytes;
    if (c.bytes && src < dst + c.bytes && dst < src + c.bytes)
        return error(ErrorCode::InvalidInput, "overlapping copy");
    return {};
}
Submission UserptrStaging::submit(const Operation& operation) {
    if (!ready_) return {{}, error(ErrorCode::Unsupported, "USERPTR not initialized")};
    const auto* c = std::get_if<Copy>(&operation);
    if (!c) return {{}, error(ErrorCode::Unsupported, "collective unsupported")};
    if (auto e = validate(*c)) return {{}, e};
    if (current_) return {{}, error(ErrorCode::Busy, "staging ring busy")};
    if (sequence_ == std::numeric_limits<uint64_t>::max()) return {{}, error(ErrorCode::Busy, "tickets exhausted")};
    const uint64_t id = sequence_ + 1;
    results_.emplace(id, WaitStatus{}); // allocation failure before accepting work
    current_ = sequence_ = id;
    copy_ = *c;
    next_offset_ = 0;
    failure_ = {};
    return {{id, issuer_}, {}};
}
void UserptrStaging::progress() {
    // Retire both slots before refilling: never overwrite a pending staging page.
    for (auto& s : slots_) if (s.active) {
        const auto result = ops_.poll(s.token);
        if (result.completion == Completion::Pending) continue;
        s.active = false;
        if (result.completion == Completion::Failed) {
            if (!failure_) failure_ = result.error ? result.error : error(ErrorCode::ExecutionFailed, "copy failed");
        } else if (copy_.kind == CopyKind::D2H && !failure_) {
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(reinterpret_cast<void*>(copy_.destination.address + copy_.destination_offset_bytes + s.offset),
                        s.host, static_cast<size_t>(s.bytes));
        }
    }
    for (auto& s : slots_) if (!s.active && !failure_ && next_offset_ < copy_.bytes) {
        s.offset = next_offset_;
        s.bytes = std::min(config_.chunk_bytes, copy_.bytes - next_offset_);
        uint64_t src = copy_.source.address + copy_.source_offset_bytes + s.offset;
        uint64_t dst = copy_.destination.address + copy_.destination_offset_bytes + s.offset;
        const uint64_t stage = reinterpret_cast<uint64_t>(s.host);
        if (copy_.kind == CopyKind::H2D) {
            std::memcpy(s.host, reinterpret_cast<const void*>(src), static_cast<size_t>(s.bytes));
            std::atomic_thread_fence(std::memory_order_release);
            src = stage;
        } else dst = stage;
        if (auto e = ops_.enqueue(dst, src, s.bytes, copy_.source.dtype, s.token)) { failure_ = e; break; }
        s.active = true;
        next_offset_ += s.bytes;
    }
    const bool active = std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return s.active; });
    if (!active && (failure_ || next_offset_ == copy_.bytes)) {
        std::atomic_thread_fence(std::memory_order_acquire);
        results_.at(current_) = failure_ ? WaitStatus{Completion::Failed, failure_} : WaitStatus{Completion::Complete, {}};
        current_ = 0;
    }
}
WaitStatus UserptrStaging::wait(Ticket ticket, Timeout timeout) {
    if (!ticket.value || ticket.issuer != issuer_) return invalid("invalid or foreign ticket");
    const auto it = results_.find(ticket.value);
    if (it == results_.end()) return invalid("unknown ticket");
    if (timeout < Timeout::zero()) return invalid("negative timeout");
    if (it->second.completion != Completion::Pending) return it->second;
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        progress();
        if (it->second.completion != Completion::Pending) return it->second;
        if (timeout != Timeout::max() && std::chrono::steady_clock::now() - start >= timeout)
            return {Completion::Pending, error(ErrorCode::Timeout, "wait timed out; ticket remains live")};
        std::this_thread::yield();
    }
}
} // namespace vegajet::transport
