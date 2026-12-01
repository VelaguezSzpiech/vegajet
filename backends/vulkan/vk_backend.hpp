// SPDX-License-Identifier: AGPL-3.0-only
// Correctness-first Vulkan compute: core kernels plus dense decoder IR operations.
//
// Correctness slices (VJ-309): every buffer is host-visible and host-coherent,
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
enum class Kernel : uint32_t {
    GemvF32,
    GemvQ8,
    RmsNorm,
    SwiGlu,
    Softmax,
    Elementwise,
    Embed,
    Rope,
    Attention,
    KvAppend,
    GemvQ4,
    Count
};

inline constexpr const char* kernel_name(Kernel k) {
    switch (k) {
    case Kernel::GemvF32:
        return "gemv_f32";
    case Kernel::GemvQ8:
        return "gemv_q8_0";
    case Kernel::RmsNorm:
        return "rmsnorm_f32";
    case Kernel::SwiGlu:
        return "swiglu";
    case Kernel::Softmax:
        return "softmax";
    case Kernel::Elementwise:
        return "elementwise";
    case Kernel::Embed:
        return "embed";
    case Kernel::Rope:
        return "rope";
    case Kernel::Attention:
        return "attention";
    case Kernel::KvAppend:
        return "kv_append";
    case Kernel::GemvQ4:
        return "gemv_q4";
    case Kernel::Count:
        break;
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

// One enumerated physical device, reduced to what VJ_VK_DEVICE selection needs. device_type holds a
// VkPhysicalDeviceType value (4 is VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU).
struct DeviceEntry {
    std::string name;
    uint32_t device_type = 0;
};

// Device order on a mixed machine is not the gfx906 order: the first discrete device is often an
// NVIDIA display card and the MI50s follow as RADV ones. VJ_VK_DEVICE picks a device explicitly.
//   ""          no override: first discrete device, else the first CPU device, else index 0.
//   "2"         index 2 among the enumerated physical devices.
//   "radv"      first device whose name contains "radv" (case-insensitive).
//   "RADV#1"    second such match; '#' starts the occurrence suffix ('\#' matches a literal '#').
// Returns the index into devices, or -1 with a human-readable reason in error naming VJ_VK_DEVICE.
// A set-but-unmatched VJ_VK_DEVICE is an error, never a fallback.
int select_device(const std::vector<DeviceEntry>& devices, const std::string& spec, std::string& error);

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
    // When device_spec is non-empty, it overrides VJ_VK_DEVICE for this call without mutating env.
    bool init(const std::string& device_spec = {});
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

    // Correctness-first dense helpers. All lengths are checked before dispatch.
    bool elementwise(const std::vector<float>&, const std::vector<float>&, std::vector<float>&, bool multiply = false);
    bool embed(const std::vector<uint32_t>&, const std::vector<float>&, std::vector<float>&, uint32_t vocab,
               uint32_t width);
    bool rope(const std::vector<float>&, const std::vector<float>& angles, std::vector<float>&, uint32_t rows,
              uint32_t heads, uint32_t width, uint32_t rotary, bool split_half);
    bool attention(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                   std::vector<float>& y, uint32_t rows, uint32_t heads, uint32_t kv_heads, uint32_t width,
                   uint32_t tokens, uint32_t offset, float scale, bool causal, uint32_t window = 0,
                   const std::vector<float>& sinks = {});
    bool kv_append(const std::vector<float>& old_data, const std::vector<float>& new_data, std::vector<float>&);
    // Canonical upload blocks: fp16 d, fp16 m, 16 code bytes per 32 weights.
    // format 0: Q4_0 low/high halves, 1: native signed DOT8 consecutive nibbles,
    // 2: native Q4_A8 low/high halves (d*q + m). No activation quantization.
    bool gemv_q4(const std::vector<uint8_t>&, const float* x, float* y, uint32_t rows, uint32_t cols, uint32_t format);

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
        uint32_t heads = 0, kv_heads = 0, tokens = 0, offset = 0, window = 0, flags = 0;
    };

    bool fail(const std::string& why);
    bool skip(const std::string& why);
    int memory_type(uint32_t type_bits, uint32_t required) const;
    bool create_buffer(const void* data, uint64_t bytes, Buffer& out);
    void destroy_buffer(Buffer& buffer);
    bool ensure_pipeline(Kernel kernel);
    bool dispatch(Kernel kernel, Buffer& a, Buffer& b, Buffer& c, uint32_t groups, const PushParams& params);

    bool run(Kernel, const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes, void* y, uint64_t y_bytes,
             uint32_t invocations, const PushParams&);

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
