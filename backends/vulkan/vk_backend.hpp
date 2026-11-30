// SPDX-License-Identifier: AGPL-3.0-only
// First Vulkan compute slice: device layer plus the five core kernels (f32 GEMV, Q8_0 GEMV,
// RMSNorm, SwiGLU, softmax).
//
// Scope of this slice (VJ-309 / C309-2..C309-3): every buffer is host-visible and host-coherent,
// one buffer object per operand, one dispatch per call, no pipeline cache persistence and no
// tiled/persistent kernels. It is the correctness baseline a lavapipe oracle can check; the
// bandwidth work (suballocation, staging, pipelined batches) belongs to C309-4+.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "backends/vulkan/vk_api.hpp"

namespace vj::vk {

// Kernel order is the shader order in vk_spirv_gen.h; do not reorder one without the other.
enum class Kernel : uint32_t { GemvF32 = 0, GemvQ8 = 1, RmsNorm = 2, SwiGlu = 3, Softmax = 4, Count = 5 };

inline constexpr const char* kernel_name(Kernel k) {
    switch (k) {
        case Kernel::GemvF32: return "gemv_f32";
        case Kernel::GemvQ8: return "gemv_q8_0";
        case Kernel::RmsNorm: return "rmsnorm_f32";
        case Kernel::SwiGlu: return "swiglu";
        case Kernel::Softmax: return "softmax";
        case Kernel::Count: break;
    }
    return "?";
}

struct Caps {
    std::string device_name;
    uint32_t api_version = 0;
    uint32_t driver_version = 0;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t device_type = 0;
    uint32_t max_push_constants = 0;
    uint64_t max_storage_range = 0;
    // gfx906 under RADV reports a 64-wide subgroup and no cooperative matrix; recorded so the same
    // capability logic can gate kernels on both backends later.
    bool wave64_only = true;
    bool cooperative_matrix = false;
};

// True when the build embedded SPIR-V (glslc or glslangValidator was present at build time).
bool shaders_embedded();
// Name of the shader source -> SPIR-V translator used at build time, or "" when unavailable.
const char* shader_tool();

class Backend {
public:
    Backend();
    ~Backend();
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

    // Creates instance, device, queue and pipelines. Returns false with a human-readable reason in
    // error() when this machine has no usable Vulkan device or no embedded SPIR-V.
    bool init();
    void shutdown();

    bool available() const { return device_ != 0; }
    // True when init() failed because this machine has no Vulkan loader/ICD/device or the build
    // embedded no SPIR-V -- i.e. the condition a test should report as "skipped", not failed.
    bool skippable() const { return skippable_; }
    const Caps& caps() const { return caps_; }
    const std::string& error() const { return error_; }

    // y[rows] = W[rows, cols] * x[cols]; W is row-major f32.
    bool gemv_f32(const float* weights, const float* x, float* y, uint32_t rows, uint32_t cols);
    // Same product with Q8_0 weights: 34-byte blocks (fp16 scale + 32 int8), cols % 32 == 0.
    bool gemv_q8_0(const uint8_t* blocks, const float* x, float* y, uint32_t rows, uint32_t cols);
    // y[t, j] = x[t, j] / sqrt(mean(x[t, :]^2) + eps) * weight[j].
    bool rmsnorm_f32(const float* x, const float* weight, float* y, uint32_t rows, uint32_t cols, float eps);
    // y[i] = silu(gate[i]) * up[i].
    bool swiglu(const float* gate, const float* up, float* y, uint32_t count);
    // Per-row softmax with max subtraction.
    bool softmax_f32(const float* x, float* y, uint32_t rows, uint32_t cols);

private:
    struct Buffer {
        api::VkBuffer handle = 0;
        api::VkDeviceMemory memory = 0;
        void* mapped = nullptr;
        uint64_t bytes = 0;
    };
    struct PushParams {
        uint32_t rows = 0;
        uint32_t cols = 0;
        uint32_t aux = 0;
        uint32_t reserved = 0;
        float param = 0.0f;
    };

    bool fail(const std::string& why);
    bool skip(const std::string& why);
    int memory_type(uint32_t type_bits, uint32_t required) const;
    bool create_buffer(const void* data, uint64_t bytes, Buffer& out);
    void destroy_buffer(Buffer& buffer);
    bool ensure_pipeline(Kernel kernel);
    bool dispatch(Kernel kernel, Buffer& a, Buffer& b, Buffer& c, uint32_t groups, const PushParams& params);

    api::Fn fn_{};
    void* library_ = nullptr;
    api::VkInstance instance_ = 0;
    api::VkPhysicalDevice physical_ = 0;
    api::VkDevice device_ = 0;
    api::VkQueue queue_ = 0;
    uint32_t queue_family_ = 0;
    api::VkCommandPool command_pool_ = 0;
    api::VkCommandBuffer command_buffer_ = 0;
    api::VkFence fence_ = 0;
    api::VkDescriptorSetLayout set_layout_ = 0;
    api::VkDescriptorPool descriptor_pool_ = 0;
    api::VkPipelineLayout pipeline_layout_ = 0;
    api::VkPipeline pipelines_[static_cast<size_t>(Kernel::Count)] = {};
    api::VkDescriptorSet descriptor_sets_[static_cast<size_t>(Kernel::Count)] = {};
    api::VkPhysicalDeviceMemoryProperties memory_properties_{};
    Caps caps_;
    bool skippable_ = false;
    std::string error_;
};

} // namespace vj::vk
