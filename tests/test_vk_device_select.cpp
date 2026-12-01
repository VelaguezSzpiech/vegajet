// SPDX-License-Identifier: AGPL-3.0-only
// VJ-309: VJ_VK_DEVICE selection against a fixed device list. No Vulkan loader, ICD or GPU involved:
// the rig enumerates an NVIDIA display card before its MI50s, so the selection has to be testable
// wherever the CPU lane runs.
#include "backends/vulkan/vk_backend.hpp"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

using vj::vk::DeviceEntry;
using vj::vk::select_device;

namespace {
// VkPhysicalDeviceType values (backends/vulkan/vk_api.hpp).
constexpr uint32_t kDiscrete = 2;
constexpr uint32_t kIntegrated = 1;
constexpr uint32_t kCpu = 4;

// Rig order: the NVIDIA display card is enumerated first and is the only device the old "first
// discrete" rule ever saw; the three MI50s follow as RADV VEGA20.
std::vector<DeviceEntry> rig() {
    return {
        {"NVIDIA GeForce RTX 3070", kDiscrete},
        {"AMD Instinct MI50/MI60 (RADV VEGA20)", kDiscrete},
        {"AMD Instinct MI50/MI60 (RADV VEGA20)", kDiscrete},
        {"AMD Instinct MI50/MI60 (RADV VEGA20)", kDiscrete},
    };
}

int expect(const char* name, const std::vector<DeviceEntry>& devices, const std::string& spec, int wanted) {
    std::string error;
    const int got = select_device(devices, spec, error);
    if (got != wanted) {
        std::printf("FAIL %s: VJ_VK_DEVICE=\"%s\" -> %d, expected %d (%s)\n", name, spec.c_str(), got, wanted,
                    error.c_str());
        std::exit(1);
    }
    if (!error.empty()) {
        std::printf("FAIL %s: index %d returned with an error set: %s\n", name, got, error.c_str());
        std::exit(1);
    }
    return got;
}

void expect_error_named(const char* name, const std::vector<DeviceEntry>& devices, const std::string& spec,
                        const char* needle) {
    std::string error;
    const int got = select_device(devices, spec, error);
    if (got >= 0 || error.find(needle) == std::string::npos) {
        std::printf("FAIL %s: VJ_VK_DEVICE=\"%s\" -> %d with \"%s\"; wanted no index and an error containing "
                    "\"%s\"\n",
                    name, spec.c_str(), got, error.c_str(), needle);
        std::exit(1);
    }
}

void expect_error(const char* name, const std::vector<DeviceEntry>& devices, const std::string& spec) {
    std::string error;
    const int got = select_device(devices, spec, error);
    if (got >= 0 || error.find("VJ_VK_DEVICE") == std::string::npos) {
        std::printf("FAIL %s: VJ_VK_DEVICE=\"%s\" -> %d with \"%s\"; wanted no index and an error naming "
                    "VJ_VK_DEVICE\n",
                    name, spec.c_str(), got, error.c_str());
        std::exit(1);
    }
}
} // namespace

int main() {
    try {
        const std::vector<DeviceEntry> devices = rig();

        // Unset keeps today's behaviour exactly: first discrete device, whatever its vendor.
        expect("unset-rig", devices, "", 0);
        expect("unset-cpu-only", {{"llvmpipe (LLVM 18.1.8, 256 bits)", kCpu}}, "", 0);
        expect("unset-integrated-first",
               {{"AMD Radeon Graphics (RADV RENOIR)", kIntegrated},
                {"llvmpipe (LLVM 18.1.8, 256 bits)", kCpu},
                {"AMD Instinct MI50/MI60 (RADV VEGA20)", kDiscrete}},
               "", 2);
        // No discrete device: the last CPU device (lavapipe) wins, never an integrated one; none at all -> 0.
        expect("unset-no-discrete-cpu-wins",
               {{"llvmpipe (LLVM 18.1.8, 256 bits)", kCpu}, {"AMD Instinct MI50/MI60 (RADV VEGA20)", kIntegrated}}, "",
               0);
        expect("unset-integrated-then-cpu",
               {{"AMD Radeon Graphics (RADV RENOIR)", kIntegrated}, {"llvmpipe (LLVM 18.1.8, 256 bits)", kCpu}}, "", 1);
        expect("unset-integrated-only", {{"AMD Radeon Graphics (RADV RENOIR)", kIntegrated}}, "", 0);

        // Decimal index among the enumerated physical devices.
        expect("index-0", devices, "0", 0);
        expect("index-1", devices, "1", 1);
        expect("index-3", devices, "3", 3);

        // Case-insensitive substring, optional '#N' occurrence suffix.
        expect("substring-radv", devices, "RADV", 1);
        expect("substring-lower", devices, "radv", 1);
        expect("substring-mixed", devices, "RadV Vega20", 1);
        expect("radv-0", devices, "RADV#0", 1);
        expect("radv-1", devices, "RADV#1", 2);
        expect("radv-2", devices, "radv#2", 3);
        expect("nvidia", devices, "nvidia", 0);
        expect("instinct-hash-0", devices, "Instinct#0", 1);

        // Set but unmatched, out of range or malformed: an error, never a fallback to device 0.
        expect_error("no-such-name", devices, "VEGA10");
        expect_error("radv-3", devices, "RADV#3");
        expect_error("radv-99", devices, "RADV#99");
        expect_error("index-4", devices, "4");
        expect_error("index-huge", devices, "99999999999999999999999");
        expect_error("occurrence-huge", devices, "RADV#99999999999999999999999");
        expect_error("empty-pattern", devices, "#1");
        expect_error("bad-suffix", devices, "RADV#x");
        expect_error("bad-suffix-double-hash", devices, "RADV##1");
        expect("index-with-hash-zero", devices, "0#0", 0);
        // An empty enumeration is init()'s existing "no device" path, not a VJ_VK_DEVICE mismatch.
        expect_error_named("no-devices", std::vector<DeviceEntry>{}, "", "no Vulkan physical device");
        expect_error_named("no-devices-index", std::vector<DeviceEntry>{}, "0", "no Vulkan physical device");
        expect_error_named("no-devices-name", std::vector<DeviceEntry>{}, "RADV", "no Vulkan physical device");

        std::printf("ok: VJ_VK_DEVICE selection\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
}
