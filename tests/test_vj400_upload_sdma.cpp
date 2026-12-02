// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only checks of the VJ-400 upload-device CONTRACT (include/vegajet/upload_device.hpp) and of its one consumer,
// SdmaUploadDevice, against the CPU build's KFD stub. On a host where the device runtime cannot open a card the
// adapter must refuse to open and to create a queue, must never claim sdma_upload, and must refuse well-formed
// requests as Unsupported and malformed ones as InvalidInput without counting any transfer. That is what makes
// "engine sdma" in a rig result mean the device ran the copy: without a device the same code path fails.
//
// Which refusal wins first for a well-formed buffer (no device open -> Unsupported) is the adapter's choice, see
// validate_dst; the test pins the code, not the order of the field checks behind it.
// The GPU legs are checked on the rig by vj400_upload_bench (built only when not VEGAJET_CPU_ONLY; cmake/lanes/
// vj400.cmake) and the MANUAL_RUN step that runs it is pinned by tools/check_vj400_manual_step.py.
#include "core/kfd_device.hpp"
#include "core/upload_device_sdma.hpp"
#include "vegajet/upload_device.hpp"

#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace up = vegajet::upload;
namespace kfd = vegajet::kfd;
namespace st = vegajet::status;
namespace tr = vegajet::transport;

namespace {
void check(bool yes, const char* why) {
    if (!yes) throw std::runtime_error(why);
}

tr::DeviceBuffer device_buffer(uint64_t bytes, int32_t index = 0) {
    return tr::DeviceBuffer{index, 0x1000, bytes, tr::DType::U8, 8, tr::AddressKind::VirtualAddress};
}
} // namespace

int main() {
    try {
        // The contract's own defaults: a host address is never a device buffer.
        const up::DeviceInfo bare;
        check(bare.device_index == tr::host_device && !bare.sdma_upload && bare.engine.empty(),
              "DeviceInfo defaults must describe a host device");

        kfd::Device rt; // CPU stub: no /dev/kfd is opened, every device primitive reports unavailable
        up::SdmaUploadDevice adapter(rt, 0, ".");
        check(adapter.info().device_index == 0, "adapter must name its local device ordinal");
        check(adapter.info().engine == "sdma", "adapter engine label is the device transfer engine");
        check(!adapter.info().sdma_upload, "no upload claim before an engine exists");

        // The device runtime is CPU-only here: no code object loads, no queue is created, no upload is claimed.
        check(!adapter.open(), "adapter opened without a device runtime");
        check(!adapter.reason().empty(), "open refusal without a reason");
        check(!adapter.ensure_sdma(), "SDMA queue claimed without a device runtime");
        check(!adapter.reason().empty(), "queue refusal without a reason");
        check(!adapter.info().sdma_upload, "SDMA upload claimed without a queue");

        // Requests the contract can reject on their fields alone: InvalidInput, and no device leg attempted. The
        // adapter's own order (no device open first) is not pinned here, so these run with the stub in its default
        // state and accept the same code path a device build takes once a card is open.
        const char src[64] = {0, 1, 2, 3};
        tr::DeviceBuffer b = device_buffer(4096);
        b.device_index = tr::host_device;
        check(adapter.upload_range(src, 64, b, 0).code == st::ErrorCode::InvalidInput,
              "host destination accepted as a device");
        check(adapter.upload_range(nullptr, 64, device_buffer(64), 0).code == st::ErrorCode::InvalidInput,
              "null source accepted");
        check(adapter.upload_range(src, 0, device_buffer(64), 0).code == st::ErrorCode::InvalidInput,
              "empty upload accepted");
        check(adapter.upload_range(src, 64, device_buffer(64), 32).code == st::ErrorCode::InvalidInput,
              "upload overrun accepted");
        // 60 bytes from offset 8: inside the 64-byte extent, but the range is not a 4-byte multiple (SDMA COPY_LINEAR).
        check(adapter.upload_range(src, 60, device_buffer(64), 8).code == st::ErrorCode::InvalidInput,
              "unaligned extent accepted");
        tr::DeviceBuffer handle = device_buffer(64);
        handle.address_kind = tr::AddressKind::RegisteredHandle;
        check(adapter.upload_range(src, 64, handle, 0).code == st::ErrorCode::InvalidInput,
              "opaque registration handle accepted");
        check(adapter.download_range(0x1000, 0, nullptr, 64, up::CopyMode::Sdma).code == st::ErrorCode::InvalidInput,
              "null download destination accepted");
        const std::vector<uint8_t> sink(64);
        check(adapter.download_range(0x1000, 0, const_cast<uint8_t*>(sink.data()), 0, up::CopyMode::Compute).code ==
                  st::ErrorCode::InvalidInput,
              "empty download accepted");
        check(adapter.download_range(0x1002, 0, const_cast<uint8_t*>(sink.data()), 64, up::CopyMode::Sdma).code ==
                  st::ErrorCode::InvalidInput,
              "unaligned download source accepted");
        check(adapter.uploads() == 0 && adapter.upload_sdma_legs() == 0, "a refused upload was counted");

        // A well-formed upload cannot be served without a device: Unsupported with the reason, no claim, no fallback
        // (a host-memory fallback would have counted an upload). The download leg refuses the same way for both modes.
        for (const auto mode : {up::CopyMode::Sdma, up::CopyMode::Compute}) {
            const auto up_refused = adapter.upload_range(src, 64, device_buffer(64), 0);
            check(up_refused.code == st::ErrorCode::Unsupported, "device-less upload not refused as unsupported");
            check(!up_refused.message.empty(), "device-less upload refusal without a reason");
            const auto down_refused =
                adapter.download_range(0x1000, 0, const_cast<uint8_t*>(sink.data()), 64, mode);
            check(down_refused.code == st::ErrorCode::Unsupported, "device-less download not refused as unsupported");
        }
        check(adapter.uploads() == 0 && adapter.upload_bytes() == 0 && adapter.downloads() == 0 &&
                  adapter.upload_sdma_legs() == 0,
              "a refused transfer was counted as complete");
        check(!adapter.info().sdma_upload, "SDMA upload claimed after refusals");

        std::printf("VJ-400 upload-device contract checks PASS (CPU KFD stub: every device leg refused, nothing claimed)\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
