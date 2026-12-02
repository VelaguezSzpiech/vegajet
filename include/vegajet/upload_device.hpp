// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// Contract: the host-side device an UploadQueue uploads into. It is the one place that says "bytes left host
// memory and reached the device", so a caller can tell a device transfer from a host copy without asking which
// engine ran. Implementations: core/upload_device_sdma.hpp (KFD/SDMA, gfx906 rig) and the CPU mock in
// tests/test_vj400_upload.cpp (the lease-protocol checks). Append-only additions only.
//
// Rules an implementation must keep, for the lease protocol to stay sound:
//  - upload_range() returns only after the destination holds every source byte (synchronous visibility); a
//    caller may reuse or free the host range the moment it returns true.
//  - The destination is a transport::DeviceBuffer with device_index != transport::host_device (a local device
//    ordinal, never a rank), AddressKind::VirtualAddress, an 8-byte aligned address and `bytes` <= buffer.bytes.
//  - Nothing here registers or pins host memory: a device adapter that needs a pinned staging area owns and
//    registers it itself (the SDMA adapter owns one bounded bounce BO).
//  - Failure records a message and leaves no partial claim behind: the caller marks the upload Failed, never
//    Complete. No implicit host-memory fallback: the engine it names is the engine that ran.
#include "vegajet/error.hpp"
#include "vegajet/transport.hpp"

#include <cstdint>
#include <string>

namespace vegajet::upload {
// Download leg, used by the round-trip check that proves the bytes really were on the device.
enum class CopyMode {
    Sdma,    // destination VA -> host through the device's own transfer engine
    Compute, // destination VA -> host through a compute-copy kernel on the device's queue
};

struct DeviceInfo {
    int32_t device_index = transport::host_device; // local device ordinal of this adapter's device
    bool sdma_upload = false;                      // the H2D leg runs on a device transfer engine (no host memcpy)
    uint64_t staging_bytes = 0;                    // engine staging buffer the upload leg cycles (0 = direct)
    std::string engine;                            // engine label a result may quote, e.g. "engine sdma"
};

class UploadDevice {
  public:
    virtual ~UploadDevice() = default;
    virtual DeviceInfo info() const = 0;
    // Host `src` -> device VA `dst.address + dst_offset`, `bytes` long. Synchronous on success.
    virtual status::Error upload_range(const void* src, uint64_t bytes, const transport::DeviceBuffer& dst,
                                       uint64_t dst_offset) = 0;
    // Device VA `src.address + src_offset` -> host `dst`, `bytes` long; `mode` selects the engine.
    virtual status::Error download_range(uint64_t src_address, uint64_t src_offset, void* dst, uint64_t bytes,
                                         CopyMode mode) = 0;
};
} // namespace vegajet::upload
