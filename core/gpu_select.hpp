// SPDX-License-Identifier: AGPL-3.0-only
// Per-process GPU selection: `--gpu <spec>` on the command line or VJ_GPU_DEVICES in the environment.
//
// A spec is "all" (or empty), one index "1", a list "0,2", a range "1-2", or a mix "0,2-3". Indices are positions
// in the gfx906 enumeration: KFD topology nodes with gfx_target_version 90006, ordered by PCI location_id. That is
// exactly the order of kfd::Runtime::scan_gfx906_topology(), so index 0 is the same card in `vegajet --gpu list`,
// `vegajet doctor` and the runtime. --gpu wins over VJ_GPU_DEVICES, which wins over "all".
//
// The CLI resolves the selection once and exports it as VJ_GPU_DEVICES (canonical form), and kfd::Runtime::init()
// applies filter_from_env() to its device list, so every GPU path in the process (bench, run, soak, serve, doctor's
// live-link probe, the Ornith engine) sees only the selected cards. A worker started with `--gpu 1` therefore owns
// exactly one MI50, which is what tools/swarm_router.py expects of an N=1 worker.
// scan_topology() only reads sysfs text files under `root`; it never opens /dev/kfd or a render node.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace vegajet::gpusel {

constexpr const char* kEnvVar = "VJ_GPU_DEVICES";
constexpr uint32_t kMaxIndex = 63;

struct Selection {
    bool all = true;
    std::vector<uint32_t> indices;  // ascending, unique; empty when `all`
    std::string source = "default"; // "default", "--gpu" or "VJ_GPU_DEVICES"
};

bool parse(const std::string& spec, Selection& out, std::string* err);
// flag: the --gpu value (nullptr when the flag was not given); env_value: getenv(kEnvVar) (may be nullptr).
bool resolve(const std::string* flag, const char* env_value, Selection& out, std::string* err);
std::string canonical(const Selection& s);  // "all" or "0,2,3"
// Positions picked out of n devices. False (err set) when an index is >= n.
bool pick(const Selection& s, size_t n, std::vector<size_t>& out, std::string* err);

template <class T>
bool filter(std::vector<T>& devs, const Selection& s, std::string* err) {
    std::vector<size_t> idx;
    if (!pick(s, devs.size(), idx, err)) return false;
    std::vector<T> out;
    out.reserve(idx.size());
    for (size_t i : idx) out.push_back(devs[i]);
    devs.swap(out);
    return true;
}

// Metadata-bearing runtime entries can identify repeated physical locations.
// Capacity-only callers have no identity and cannot perform this check.
template <class T, class = void> struct HasLocation : std::false_type {};
template <class T> struct HasLocation<T, std::void_t<decltype(std::declval<T>().domain),
                                                     decltype(std::declval<T>().location_id),
                                                     decltype(std::declval<T>().node_id)>> : std::true_type {};

// Applies selection, then checks known physical identities before runtime opens devices.
template <class T>
bool filter_from_env(std::vector<T>& devs, std::string* err) {
    const char* e = std::getenv(kEnvVar);
    if (e) {
        Selection s;
        std::string why;
        if (!parse(e, s, &why) || !filter(devs, s, &why)) {
            if (err) *err = std::string(kEnvVar) + "=" + e + ": " + why;
            return false;
        }
    }
    if constexpr (HasLocation<T>::value) {
        for (size_t i = 0; i < devs.size(); ++i)
            for (size_t j = 0; j < i; ++j)
                if (devs[i].location_id != 0 && devs[i].location_id == devs[j].location_id &&
                    devs[i].domain == devs[j].domain) {
                    if (err) *err = "physical GPU alias: topology nodes " + std::to_string(devs[j].node_id) +
                                    " and " + std::to_string(devs[i].node_id) + " share a PCI location";
                    return false;
                }
    }
    return true;
}

struct Device {
    uint32_t index = 0;  // position in the enumeration
    uint32_t node_id = 0, gpu_id = 0, location_id = 0, drm_render_minor = 0, simd_count = 0;
    uint64_t vram_bytes = 0;
};

// Read-only scan of <root>/sys/class/kfd/kfd/topology/nodes, same filter and order as the KFD runtime.
std::vector<Device> scan_topology(const std::string& root);
// Root for scan_topology(): VJ_SYSFS_ROOT (tests, containers with a bind-mounted sysfs) or "/".
std::string sysfs_root();
// Table for `--gpu list`; selected devices are marked with '*'.
std::string format_list(const std::vector<Device>& devs, const Selection& s);

}  // namespace vegajet::gpusel
