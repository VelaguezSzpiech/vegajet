// SPDX-License-Identifier: AGPL-3.0-only
#include "core/upload_device_sdma.hpp"

#include <algorithm>
#include <cstring>

namespace vegajet::upload {
namespace st = vegajet::status;
namespace tr = vegajet::transport;

namespace {
// SDMA v4.0 COPY_LINEAR needs 4-byte multiples; SDMA_OP_NOP is 0, so a tail is rounded up.
constexpr uint64_t kAlignment = 4;
// Compute-copy kernel of vj_kfd_base.hsaco (kfd_memcpy_u32(dst, src, n_u32), 256 u32 per work item).
constexpr const char* kMemcpyKernel = "kfd_memcpy_u32";
constexpr uint64_t kComputeChunkCap = 4ull * 1024ull * 1024ull; // the runtime's safe CWSR chunk cap

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }
} // namespace

SdmaUploadDevice::SdmaUploadDevice(kfd::Device& device, size_t gpu_idx, const std::string& hsaco_dir)
    : device_(device), gpu_idx_(gpu_idx), hsaco_dir_(hsaco_dir) {
    info_.device_index = static_cast<int32_t>(gpu_idx); // local ordinal, not a rank
    info_.engine = "sdma";
}

bool SdmaUploadDevice::open() {
    if (opened_) return true;
    if (gpu_idx_ >= device_.num_gpus()) {
        reason_ = "GPU index " + std::to_string(gpu_idx_) + " out of range (" + std::to_string(device_.num_gpus()) + " open)";
        return false;
    }
    const std::string base = hsaco_dir_ + "/vj_kfd_base.hsaco";
    if (!device_.load_hsaco(gpu_idx_, base, &reason_)) {
        reason_ = "transfer code object " + base + ": " + reason_;
        return false;
    }
    if (!device_.get_kernel(gpu_idx_, kMemcpyKernel)) {
        reason_ = std::string("transfer code object ") + base + " lacks " + kMemcpyKernel;
        return false;
    }
    opened_ = true;
    return true;
}

bool SdmaUploadDevice::ensure_sdma() {
    if (gpu_idx_ >= device_.num_gpus()) {
        reason_ = "no device is open at ordinal " + std::to_string(gpu_idx_);
        return false;
    }
    // An engine copy of the device's own staging page creates the queue without touching any adapter buffer; the
    // runtime then reuses this queue for every later call. sdma_info() carries the creation error on refusal.
    std::string why;
    if (!device_.sdma_copy(gpu_idx_, device_.host_pinned_arena().va, device_.host_pinned_arena().va, kAlignment,
                           nullptr, nullptr, &why) ||
        !device_.sdma_info(gpu_idx_).created) {
        const auto info = sdma_info();
        reason_ = "SDMA queue unavailable: " + (info.error.empty() ? why : info.error);
        return false;
    }
    sdma_ok_ = sdma_checked_ = true;
    info_.sdma_upload = true;
    info_.staging_bytes = 0;
    reason_.clear();
    return true;
}

bool SdmaUploadDevice::sdma_ready() {
    // The queue is created once per process lifetime (the runtime never destroys it before shutdown). A device that
    // cannot have one is not retried on every byte: the refusal is sticky until the adapter is re-created.
    if (sdma_ok_) return true;
    if (sdma_checked_) return false;
    return ensure_sdma();
}

st::Error SdmaUploadDevice::validate_dst(const tr::DeviceBuffer& dst, uint64_t dst_offset, uint64_t bytes) const {
    // Field checks first: they depend only on the descriptor, so they are what a caller sees on any host.
    if (dst.device_index == tr::host_device)
        return {st::ErrorCode::InvalidInput, "upload destination is a host buffer, not a device"};
    if (bytes == 0) return {st::ErrorCode::InvalidInput, "empty upload"};
    if (dst.address_kind != tr::AddressKind::VirtualAddress)
        return {st::ErrorCode::InvalidInput, "upload destination must be a device VA (RegisteredHandle is opaque)"};
    if ((dst.address % kAlignment) != 0) return {st::ErrorCode::InvalidInput, "device VA is not 4-byte aligned"};
    if (dst_offset > dst.bytes || bytes > dst.bytes - dst_offset)
        return {st::ErrorCode::InvalidInput, "upload overruns the destination extent"};
    if ((dst_offset % kAlignment) != 0 || (bytes % kAlignment) != 0)
        return {st::ErrorCode::InvalidInput, "upload range is not a 4-byte multiple"};
    // Then the device: with no card open the adapter's ordinal cannot be matched, and nothing may be claimed.
    if (gpu_idx_ >= device_.num_gpus())
        return {st::ErrorCode::Unsupported, "no device is open at ordinal " + std::to_string(gpu_idx_)};
    if (dst.device_index != info_.device_index)
        return {st::ErrorCode::InvalidInput,
                "upload destination names device " + std::to_string(dst.device_index) + ", adapter owns " +
                    std::to_string(info_.device_index)};
    return {};
}

st::Error SdmaUploadDevice::upload_range(const void* src, uint64_t bytes, const tr::DeviceBuffer& dst,
                                         uint64_t dst_offset) {
    if (!src) return {st::ErrorCode::InvalidInput, "null upload source"};
    if (const auto bad = validate_dst(dst, dst_offset, bytes); bad) return bad;
    if (!sdma_ready()) return {st::ErrorCode::ExecutionFailed, reason_};
    std::string why;
    if (!device_.sdma_upload(gpu_idx_, dst.address + dst_offset, src, bytes, &why))
        // No silent host-memory fallback: a refused engine copy fails the upload, the reason included.
        return {st::ErrorCode::ExecutionFailed, "SDMA H2D upload refused: " + why};
    ++uploads_;
    upload_bytes_ += bytes;
    ++upload_sdma_legs_;
    return {};
}

st::Error SdmaUploadDevice::download_range(uint64_t src_address, uint64_t src_offset, void* dst, uint64_t bytes,
                                           CopyMode mode) {
    // Field checks first, then the device (no card open => Unsupported, and nothing may be claimed).
    if (!dst) return {st::ErrorCode::InvalidInput, "null download destination"};
    if (bytes == 0) return {st::ErrorCode::InvalidInput, "empty download"};
    if ((src_address % kAlignment) != 0)
        return {st::ErrorCode::InvalidInput, "download source VA is not 4-byte aligned"};
    if ((bytes % kAlignment) != 0) return {st::ErrorCode::InvalidInput, "download range is not a 4-byte multiple"};
    if (gpu_idx_ >= device_.num_gpus())
        return {st::ErrorCode::Unsupported, "no device is open at ordinal " + std::to_string(gpu_idx_)};
    const uint64_t src_va = src_address + src_offset;
    std::string why;
    if (mode == CopyMode::Sdma) {
        if (!sdma_ready()) return {st::ErrorCode::ExecutionFailed, reason_};
        // Device VA -> host page through the engine: the reverse of the upload leg, on the same queue. Larger ranges
        // are chunked by the runtime's staging page; each chunk is awaited before the next starts.
        if (!device_.sdma_download(gpu_idx_, dst, src_va, bytes, &why))
            return {st::ErrorCode::ExecutionFailed, "SDMA D2H download refused: " + why};
    } else {
        if (bytes > device_.host_pinned_arena().size)
            return {st::ErrorCode::InvalidInput, "download exceeds the pinned host arena"};
        if (!open()) return {st::ErrorCode::ExecutionFailed, reason_};
        // The arena is a GPU-visible USERPTR BO on this card, so the kernel writes host pages directly; the memcpy
        // below is a blind copy of pages the GPU just wrote, not the device leg.
        if (const auto bad = compute_copy(device_.host_pinned_arena().va, src_va, bytes, "download"); bad) return bad;
        std::memcpy(dst, device_.host_pinned_arena().host_ptr, static_cast<size_t>(bytes));
    }
    ++downloads_;
    download_bytes_ += bytes;
    return {};
}

st::Error SdmaUploadDevice::compute_copy(uint64_t dst_va, uint64_t src_va, uint64_t bytes, const char* leg) {
    const kfd::LoadedKernel* k = device_.get_kernel(gpu_idx_, kMemcpyKernel);
    if (!k) return {st::ErrorCode::ExecutionFailed, std::string(leg) + ": missing kernel " + kMemcpyKernel};
    for (uint64_t done = 0; done < bytes;) {
        struct {
            uint64_t dst, src, n_u32;
        } ka{dst_va + done, src_va + done, 0};
        // The pinned host arena is the leg's only host buffer; never run past it.
        const uint64_t chunk = std::min({bytes - done, kComputeChunkCap, device_.host_pinned_arena().size});
        ka.n_u32 = (align_up(chunk, 4) + 3u) / 4u;
        const uint32_t grid = static_cast<uint32_t>(((ka.n_u32 + 255u) / 256u) * 256u);
        if (!device_.dispatch_sync(gpu_idx_, *k, grid, 1, 1, 256, 1, 1, &ka, sizeof(ka), 0))
            return {st::ErrorCode::ExecutionFailed, std::string(leg) + " compute copy failed on the AQL queue"};
        done += chunk;
    }
    return {};
}

} // namespace vegajet::upload
