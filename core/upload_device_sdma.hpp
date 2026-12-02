// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ-400 H2D upload adapter over the KFD/SDMA copy engine (core/kfd_device.hpp). It implements the
// upload::UploadDevice contract (include/vegajet/upload_device.hpp) with the engine, not with a host memcpy:
//
//   host -> kfd::Device::sdma_upload -> device VA          (H2D, SDMA v4.0 linear copy)
//   device VA -> kfd::Device::sdma_copy | compute-copy -> host   (D2H, for the round-trip check)
//
// The source is already GPU-visible? Then the adapter's caller passes the device-side VA directly as the
// destination of kfd::Device::sdma_copy (sdma_copy_is_available()/sdma_upload both exist; upload_range is the
// non-visible path, which stages through the engine's own bounded bounce BO inside the runtime).
//
// Everything device-side goes through VegaJet's own KFD runtime: no HIP/ROCm runtime is linked, and the class is
// compiled only in !VEGAJET_CPU_ONLY builds (cmake/lanes/vj400.cmake). It never creates a queue of its own: the
// runtime creates the SDMA queue on the first copy (Device::sdma_copy) and reuses it for every upload.
//
// The compute-copy download leg needs the runtime's transfer kernel (kfd_memcpy_u32 of vj_kfd_base.hsaco) and the
// device's pinned host arena; open() loads it (needs VEGAJET_HSACO_DIR / the build dir as every GPU tool does).
#include "core/kfd_device.hpp"
#include "vegajet/upload_device.hpp"

#include <cstdint>

namespace vegajet::upload {

class SdmaUploadDevice final : public UploadDevice {
  public:
    // `gpu_idx`: position in the runtime's own enumeration (0 after VJ_GPU_DEVICES filtering = the leased card).
    // No VRAM arena of its own: the adapter stages through the engine's bounce page inside the runtime and, for the
    // compute-copy download leg, the device's pinned host arena. The runtime's arena sizing is the caller's init().
    SdmaUploadDevice(kfd::Device& device, size_t gpu_idx, const std::string& hsaco_dir);
    ~SdmaUploadDevice() override = default;
    SdmaUploadDevice(const SdmaUploadDevice&) = delete;
    SdmaUploadDevice& operator=(const SdmaUploadDevice&) = delete;

    // Loads the transfer code object the COMPUTE-copy download leg needs. Idempotent; the SDMA legs do not need it.
    // False with reason() on failure.
    bool open();
    // Creates the SDMA queue now (otherwise the first upload/download does). Its creation error becomes reason().
    // Call it up front so "engine sdma" is established before any byte moves.
    bool ensure_sdma();

    DeviceInfo info() const override { return info_; }
    status::Error upload_range(const void* src, uint64_t bytes, const transport::DeviceBuffer& dst,
                               uint64_t dst_offset) override;
    status::Error download_range(uint64_t src_address, uint64_t src_offset, void* dst, uint64_t bytes,
                                 CopyMode mode) override;

    uint64_t uploads() const { return uploads_; }
    uint64_t upload_bytes() const { return upload_bytes_; }
    uint64_t downloads() const { return downloads_; }
    uint64_t download_bytes() const { return download_bytes_; }
    // The engine the last completed upload leg ran on, and how many legs ran on each; a host fallback would show up
    // here as a compute leg and the upload would fail instead (see upload_range).
    uint64_t upload_sdma_legs() const { return upload_sdma_legs_; }
    kfd::Device::SdmaInfo sdma_info() const { return device_.sdma_info(gpu_idx_); }
    const std::string& reason() const { return reason_; }

  private:
    status::Error validate_dst(const transport::DeviceBuffer& dst, uint64_t dst_offset, uint64_t bytes) const;
    status::Error compute_copy(uint64_t dst_va, uint64_t src_va, uint64_t bytes, const char* leg);
    [[nodiscard]] bool sdma_ready();

    kfd::Device& device_;
    const size_t gpu_idx_;
    const std::string hsaco_dir_;
    DeviceInfo info_;
    std::string reason_;
    bool opened_ = false;
    bool sdma_ok_ = false; // a queue exists; cleared for good once the engine refuses
    bool sdma_checked_ = false;
    uint64_t uploads_ = 0, upload_bytes_ = 0, downloads_ = 0, download_bytes_ = 0, upload_sdma_legs_ = 0;
};

} // namespace vegajet::upload
