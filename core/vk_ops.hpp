// SPDX-License-Identifier: AGPL-3.0-only
// The Vulkan backend's CLI surface (VJ-309): `vegajet vk-smoke` and `vegajet bench --backend vulkan
// --op <REGISTER>` land here. Only the VJ-309 kernels and the dense IR executor are reachable: the
// backend runs host-visible buffers one dispatch at a time, not a model. Anything else that asks for
// `--backend vulkan` fails in cli/bench.cpp with the register list from the FeatureRegistry.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace vegajet::vkcli {

// One register of the CLI surface. Rope/Attention/KvAppend/Embed/Elementwise are wired only through
// the dense IR executor (tests/test_vk_dense.cpp), not as standalone registers.
struct Tested {
    enum class Kernel {
        GemvF32,
        GemvQ8,
        GemvQ4,
        RmsNorm,
        SwiGlu,
        Softmax,
        Rope,
        Attention,
        KvAppend,
        Embed,
        Elementwise,
        Count,
        All,
    };
    Kernel kernel = Kernel::Count;
    std::string context;
    size_t elements = 0;
    size_t runs = 0;
    double ms = 0.0;
};

struct Run {
    bool ok = false;
    bool skipped = false;   // no loader/ICD/device/SPIR-V or lane not built: not a failure
    std::string init_error; // why it could not run, or which op is not wired
    std::string device;
    std::string detail; // failure detail, or the mismatch line with the kernel name
    std::vector<Tested> results;
};

struct Options {
    Tested::Kernel kernel = Tested::Kernel::All;
    // Host-visible buffers, 4 wakeups per 64-lane workgroup, repeats feeding the warm and cold
    // figures; fixed because a lavapipe smoke run must not zoom on a 24/7 host.
    uint32_t repeat = 8;
};

// Register name as it appears on the command line (gemv_f32, gemv_q8_0, gemv_q4, rmsnorm, swiglu,
// softmax), or "?" for a kernel without a standalone register.
const char* kernel_flag(Tested::Kernel kernel);
// Registers reachable now, in CLI order.
const std::vector<Tested::Kernel>& supported();
// "gemv_f32|gemv_q8_0|..." for error messages and the FeatureRegistry scope.
std::string supported_list();
std::optional<Tested::Kernel> parse_kernel(const std::string& flag);
// Human line for one result: register, fixture, elements, repeats, ms/dispatch.
std::string describe(const Tested& tested);

// Dispatch, compare against ir/cpu.cpp and repeat bitwise. Never opens a device when the lane is not
// built; backends/vulkan/vk_backend.cpp owns the loader and VJ_VK_DEVICE selection.
Run run(const Options& options);
Run run_all(const Options& options);

// Prints the run and returns its process status: 0 pass, 1 mismatch or dispatch failure, 77 skipped
// (a missing Vulkan device or an unbuilt lane is not a failure of this machine).
int cli(const Options& options, const std::string& mode);

} // namespace vegajet::vkcli
