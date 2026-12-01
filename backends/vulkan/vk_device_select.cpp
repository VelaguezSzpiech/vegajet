// SPDX-License-Identifier: AGPL-3.0-only
// VJ_VK_DEVICE device selection, kept out of vk_backend.cpp so the CPU lane can test it without a
// Vulkan loader, an ICD or vk_api.hpp.
#include "backends/vulkan/vk_backend.hpp"

#include <cctype>
#include <string>
#include <vector>

namespace vj::vk {
namespace {
std::string lowered(const std::string& text) {
    std::string out = text;
    for (char& c : out)
        c = char(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool all_digits(const std::string& text) {
    if (text.empty()) return false;
    for (char c : text)
        if (c < '0' || c > '9') return false;
    return true;
}

std::string device_list(const std::vector<DeviceEntry>& devices) {
    std::string out;
    for (size_t i = 0; i < devices.size(); ++i) {
        if (i != 0) out += ", ";
        out += std::to_string(i) + "=\"" + devices[i].name + "\"";
    }
    return out;
}
} // namespace

int select_device(const std::vector<DeviceEntry>& devices, const std::string& spec, std::string& error) {
    error.clear();
    if (devices.empty()) {
        error = "no Vulkan physical device present";
        return -1;
    }
    const std::string listed = device_list(devices);

    // Unset or empty: the historical choice, unchanged -- the first discrete device (whatever its vendor),
    // else the last CPU device (lavapipe), else index 0. Values are the Vulkan enum (vk_api.hpp).
    if (spec.empty()) {
        constexpr uint32_t kDiscreteGpu = 2; // VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
        constexpr uint32_t kCpu = 4;         // VK_PHYSICAL_DEVICE_TYPE_CPU
        int chosen = 0;
        for (size_t i = 0; i < devices.size(); ++i) {
            if (devices[i].device_type == kDiscreteGpu) return static_cast<int>(i);
            if (devices[i].device_type == kCpu) chosen = static_cast<int>(i);
        }
        return chosen;
    }

    const size_t hash = spec.find('#');
    const std::string pattern = spec.substr(0, hash);
    const std::string suffix = hash == std::string::npos ? std::string() : spec.substr(hash + 1);
    const std::string malformed = "VJ_VK_DEVICE=\"" + spec +
                                  "\" is malformed: expected an index, a device-name substring, or substring#N "
                                  "(enumerated: " +
                                  listed + ")";
    if (pattern.empty() || (!suffix.empty() && !all_digits(suffix))) {
        error = malformed;
        return -1;
    }

    if (hash == std::string::npos && all_digits(pattern)) {
        size_t index = 0;
        bool out_of_range = false;
        for (char c : pattern) {
            index = index * 10 + static_cast<size_t>(c - '0');
            if (index >= devices.size()) {
                out_of_range = true;
                break;
            }
        }
        if (out_of_range) {
            error = "VJ_VK_DEVICE=" + pattern + " is out of range: " + std::to_string(devices.size()) +
                    " device(s) enumerated (" + listed + ")";
            return -1;
        }
        return static_cast<int>(index);
    }

    // A suffix that overflows clamps to "never matches", which is what a huge N means anyway.
    constexpr size_t kNoOccurrence = static_cast<size_t>(-1);
    size_t occurrence = 0;
    for (char c : suffix) {
        if (occurrence > kNoOccurrence / 10)
            occurrence = kNoOccurrence;
        else
            occurrence = occurrence * 10 + static_cast<size_t>(c - '0');
    }
    const std::string needle = lowered(pattern);
    size_t seen = 0;
    for (size_t i = 0; i < devices.size(); ++i) {
        if (lowered(devices[i].name).find(needle) == std::string::npos) continue;
        if (seen == occurrence) return static_cast<int>(i);
        if (++seen == kNoOccurrence) break;
    }
    error = "VJ_VK_DEVICE=\"" + spec + "\" matched no enumerated device: " + std::to_string(seen) + " of " +
            std::to_string(devices.size()) + " name(s) matched, wanted occurrence " +
            (occurrence == kNoOccurrence ? std::string("an enormous") : std::to_string(occurrence)) +
            " (enumerated: " + listed + ")";
    return -1;
}

} // namespace vj::vk
