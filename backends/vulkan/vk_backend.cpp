// SPDX-License-Identifier: AGPL-3.0-only
#include "backends/vulkan/vk_backend.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <cmath>

#include <dlfcn.h>

#include "vk_spirv_gen.h"

namespace vj::vk {
namespace {
constexpr uint32_t kApiVersion10 = (1u << 22);
constexpr uint32_t kWorkgroupLanes = 64; // gfx906 is wave64-only
constexpr size_t kKernelCount = static_cast<size_t>(Kernel::Count);

uint32_t groups_for(uint32_t items, uint32_t lanes) {
    return (items + lanes - 1) / lanes;
}
} // namespace

bool shaders_embedded() {
    return VJ_VK_SPIRV_EMBEDDED != 0;
}
const char* shader_tool() {
    return VJ_VK_SHADER_TOOL;
}

Backend::Backend() = default;

Backend::~Backend() {
    shutdown();
}

bool Backend::fail(const std::string& why) {
    if (error_.empty()) error_ = why;
    return false;
}

bool Backend::skip(const std::string& why) {
    skippable_ = true;
    return fail(why);
}

int Backend::memory_type(uint32_t type_bits, uint32_t required) const {
    for (uint32_t i = 0; i < memory_properties_.memoryTypeCount; ++i) {
        if (((type_bits >> i) & 1u) == 0) continue;
        if ((memory_properties_.memoryTypes[i].propertyFlags & required) == required) return static_cast<int>(i);
    }
    return -1;
}

bool Backend::init(const std::string& device_spec) {
    error_.clear();
    skippable_ = false;
    if (!shaders_embedded()) return skip("no SPIR-V embedded (glslc/glslangValidator absent at build time)");
    if (!api::load(fn_, library_, error_)) {
        skippable_ = true;
        return false;
    }

    api::VkApplicationInfo app{};
    app.sType = api::VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "vegajet";
    app.applicationVersion = 1;
    app.pEngineName = "vegajet-vulkan";
    app.engineVersion = 1;
    app.apiVersion = kApiVersion10;
    api::VkInstanceCreateInfo instance_info{};
    instance_info.sType = api::VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app;
    if (fn_.CreateInstance(&instance_info, nullptr, &instance_) != api::VK_SUCCESS)
        return skip("vkCreateInstance failed: no Vulkan ICD for this process (set VK_ICD_FILENAMES)");

    uint32_t device_count = 0;
    api::VkResult result = fn_.EnumeratePhysicalDevices(instance_, &device_count, nullptr);
    if (result != api::VK_SUCCESS || device_count == 0) return skip("no Vulkan physical device present");
    std::vector<api::VkPhysicalDevice> devices(device_count);
    result = fn_.EnumeratePhysicalDevices(instance_, &device_count, devices.data());
    if ((result != api::VK_SUCCESS && result != api::VK_INCOMPLETE) || device_count == 0)
        return skip("vkEnumeratePhysicalDevices returned no device");

    // Pick the device VJ_VK_DEVICE names, else the first discrete device, then the first CPU device
    // (lavapipe), else device 0. A prefix-sized buffer: drivers write the whole
    // VkPhysicalDeviceProperties into it.
    alignas(16) unsigned char properties_storage[1024] = {};
    auto properties = reinterpret_cast<api::VkPhysicalDevicePropertiesPrefix*>(properties_storage);
    auto describe = [&](api::VkPhysicalDevice candidate) {
        std::memset(properties_storage, 0, sizeof(properties_storage));
        fn_.GetPhysicalDeviceProperties(candidate, properties);
        DeviceEntry entry;
        entry.name = properties->deviceName;
        entry.device_type = properties->deviceType;
        return entry;
    };
    std::vector<DeviceEntry> enumerated;
    enumerated.reserve(devices.size());
    for (auto candidate : devices)
        enumerated.push_back(describe(candidate));
    const char* requested = std::getenv("VJ_VK_DEVICE");
    const std::string requested_spec =
        !device_spec.empty() ? device_spec : (requested == nullptr ? std::string() : std::string(requested));
    std::string selection_error;
    const int chosen = select_device(enumerated, requested_spec, selection_error);
    if (chosen < 0) {
        if (!device_spec.empty()) return fail(selection_error);
        return skip(selection_error);
    }
    physical_ = devices[static_cast<size_t>(chosen)];
    std::memset(properties_storage, 0, sizeof(properties_storage));
    fn_.GetPhysicalDeviceProperties(physical_, properties);
    caps_.device_name = properties->deviceName;
    caps_.api_version = properties->apiVersion;
    caps_.driver_version = properties->driverVersion;
    caps_.vendor_id = properties->vendorID;
    caps_.device_id = properties->deviceID;
    caps_.device_type = properties->deviceType;
    caps_.max_push_constants = properties->maxPushConstantsSize;
    caps_.max_storage_range = properties->maxStorageBufferRange;
    if (caps_.max_push_constants < sizeof(PushParams))
        return fail("device max push constant size " + std::to_string(caps_.max_push_constants) +
                    " B is below the kernel parameter block (" + std::to_string(sizeof(PushParams)) + " B)");

    uint32_t family_count = 0;
    fn_.GetPhysicalDeviceQueueFamilyProperties(physical_, &family_count, nullptr);
    std::vector<api::VkQueueFamilyProperties> families(family_count);
    fn_.GetPhysicalDeviceQueueFamilyProperties(physical_, &family_count, families.data());
    bool have_queue = false;
    for (uint32_t i = 0; i < family_count; ++i) {
        if ((families[i].queueFlags & api::VK_QUEUE_COMPUTE_BIT) && families[i].queueCount > 0) {
            queue_family_ = i;
            have_queue = true;
            break;
        }
    }
    if (!have_queue) return fail("device exposes no compute queue family");

    const float priority = 1.0f;
    api::VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = api::VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = queue_family_;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    api::VkDeviceCreateInfo device_info{};
    device_info.sType = api::VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    if (fn_.CreateDevice(physical_, &device_info, nullptr, &device_) != api::VK_SUCCESS)
        return fail("vkCreateDevice failed");
    fn_.GetDeviceQueue(device_, queue_family_, 0, &queue_);
    fn_.GetPhysicalDeviceMemoryProperties(physical_, &memory_properties_);

    api::VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = api::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = api::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = queue_family_;
    if (fn_.CreateCommandPool(device_, &pool_info, nullptr, &command_pool_) != api::VK_SUCCESS)
        return fail("vkCreateCommandPool failed");
    api::VkCommandBufferAllocateInfo buffer_info{};
    buffer_info.sType = api::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    buffer_info.commandPool = command_pool_;
    buffer_info.level = api::VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    buffer_info.commandBufferCount = 1;
    if (fn_.AllocateCommandBuffers(device_, &buffer_info, &command_buffer_) != api::VK_SUCCESS)
        return fail("vkAllocateCommandBuffers failed");
    api::VkFenceCreateInfo fence_info{};
    fence_info.sType = api::VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (fn_.CreateFence(device_, &fence_info, nullptr, &fence_) != api::VK_SUCCESS) return fail("vkCreateFence failed");

    api::VkDescriptorSetLayoutBinding bindings[3] = {};
    for (uint32_t i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = api::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = api::VK_SHADER_STAGE_COMPUTE_BIT;
    }
    api::VkDescriptorSetLayoutCreateInfo layout_info{};
    layout_info.sType = api::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.bindingCount = 3;
    layout_info.pBindings = bindings;
    if (fn_.CreateDescriptorSetLayout(device_, &layout_info, nullptr, &set_layout_) != api::VK_SUCCESS)
        return fail("vkCreateDescriptorSetLayout failed");

    api::VkDescriptorPoolSize pool_size{};
    pool_size.type = api::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = static_cast<uint32_t>(kKernelCount * 3);
    api::VkDescriptorPoolCreateInfo descriptor_pool_info{};
    descriptor_pool_info.sType = api::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    descriptor_pool_info.maxSets = static_cast<uint32_t>(kKernelCount);
    descriptor_pool_info.poolSizeCount = 1;
    descriptor_pool_info.pPoolSizes = &pool_size;
    if (fn_.CreateDescriptorPool(device_, &descriptor_pool_info, nullptr, &descriptor_pool_) != api::VK_SUCCESS)
        return fail("vkCreateDescriptorPool failed");

    api::VkPushConstantRange range{};
    range.stageFlags = api::VK_SHADER_STAGE_COMPUTE_BIT;
    range.offset = 0;
    range.size = static_cast<uint32_t>(sizeof(PushParams));
    api::VkPipelineLayoutCreateInfo pipeline_layout_info{};
    pipeline_layout_info.sType = api::VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &set_layout_;
    pipeline_layout_info.pushConstantRangeCount = 1;
    pipeline_layout_info.pPushConstantRanges = &range;
    if (fn_.CreatePipelineLayout(device_, &pipeline_layout_info, nullptr, &pipeline_layout_) != api::VK_SUCCESS)
        return fail("vkCreatePipelineLayout failed");

    for (uint32_t k = 0; k < static_cast<uint32_t>(Kernel::Count); ++k)
        if (!ensure_pipeline(static_cast<Kernel>(k))) return false;
    return true;
}

bool Backend::ensure_pipeline(Kernel kernel) {
    auto index = static_cast<size_t>(kernel);
    if (index >= kKernelCount) return fail("kernel index out of range");
    if (pipelines_[index] != 0) return true;
    if (!gen::kModules[index].data) return fail(std::string("no SPIR-V for ") + kernel_name(kernel));
    // A module whose first word is not the SPIR-V magic means the embedding went wrong (e.g. a
    // byte-swapped generator); fail here instead of handing a driver a garbage module.
    if (gen::kModules[index].count < 5 || gen::kModules[index].data[0] != 0x07230203u)
        return fail(std::string("embedded SPIR-V for ") + kernel_name(kernel) + " is not a SPIR-V module");

    api::VkShaderModuleCreateInfo module_info{};
    module_info.sType = api::VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module_info.codeSize = gen::kModules[index].count * sizeof(uint32_t);
    module_info.pCode = gen::kModules[index].data;
    api::VkShaderModule module = 0;
    if (fn_.CreateShaderModule(device_, &module_info, nullptr, &module) != api::VK_SUCCESS)
        return fail(std::string("vkCreateShaderModule failed for ") + kernel_name(kernel));

    api::VkPipelineShaderStageCreateInfo stage{};
    stage.sType = api::VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = api::VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";
    api::VkComputePipelineCreateInfo pipeline_info{};
    pipeline_info.sType = api::VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage = stage;
    pipeline_info.layout = pipeline_layout_;
    const api::VkResult created =
        fn_.CreateComputePipelines(device_, 0, 1, &pipeline_info, nullptr, &pipelines_[index]);
    fn_.DestroyShaderModule(device_, module, nullptr);
    if (created != api::VK_SUCCESS)
        return fail(std::string("vkCreateComputePipelines failed for ") + kernel_name(kernel));

    api::VkDescriptorSetAllocateInfo allocate_info{};
    allocate_info.sType = api::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate_info.descriptorPool = descriptor_pool_;
    allocate_info.descriptorSetCount = 1;
    allocate_info.pSetLayouts = &set_layout_;
    if (fn_.AllocateDescriptorSets(device_, &allocate_info, &descriptor_sets_[index]) != api::VK_SUCCESS)
        return fail("vkAllocateDescriptorSets failed");
    return true;
}

bool Backend::create_buffer(const void* data, uint64_t bytes, Buffer& out) {
    const uint64_t size = std::max<uint64_t>(bytes, 4);
    api::VkBufferCreateInfo info{};
    info.sType = api::VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = api::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.sharingMode = api::VK_SHARING_MODE_EXCLUSIVE;
    if (fn_.CreateBuffer(device_, &info, nullptr, &out.handle) != api::VK_SUCCESS) return fail("vkCreateBuffer failed");
    api::VkMemoryRequirements requirements{};
    fn_.GetBufferMemoryRequirements(device_, out.handle, &requirements);
    const int type = memory_type(requirements.memoryTypeBits,
                                 api::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | api::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (type < 0) {
        destroy_buffer(out);
        return fail("no host-visible coherent memory type for a storage buffer");
    }
    api::VkMemoryAllocateInfo allocate_info{};
    allocate_info.sType = api::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate_info.allocationSize = requirements.size;
    allocate_info.memoryTypeIndex = static_cast<uint32_t>(type);
    if (fn_.AllocateMemory(device_, &allocate_info, nullptr, &out.memory) != api::VK_SUCCESS) {
        destroy_buffer(out);
        return fail("vkAllocateMemory failed");
    }
    if (fn_.BindBufferMemory(device_, out.handle, out.memory, 0) != api::VK_SUCCESS) {
        destroy_buffer(out);
        return fail("vkBindBufferMemory failed");
    }
    if (fn_.MapMemory(device_, out.memory, 0, size, 0, &out.mapped) != api::VK_SUCCESS) {
        destroy_buffer(out);
        return fail("vkMapMemory failed");
    }
    out.bytes = size;
    if (data && bytes) std::memcpy(out.mapped, data, static_cast<size_t>(bytes));
    return true;
}

void Backend::destroy_buffer(Buffer& buffer) {
    if (buffer.mapped && fn_.UnmapMemory) fn_.UnmapMemory(device_, buffer.memory);
    buffer.mapped = nullptr;
    if (buffer.memory && fn_.FreeMemory) fn_.FreeMemory(device_, buffer.memory, nullptr);
    buffer.memory = 0;
    if (buffer.handle && fn_.DestroyBuffer) fn_.DestroyBuffer(device_, buffer.handle, nullptr);
    buffer.handle = 0;
    buffer.bytes = 0;
}

bool Backend::dispatch(Kernel kernel, Buffer& a, Buffer& b, Buffer& c, uint32_t groups, const PushParams& params) {
    auto index = static_cast<size_t>(kernel);
    if (!ensure_pipeline(kernel)) return false;

    api::VkDescriptorBufferInfo infos[3] = {};
    infos[0].buffer = a.handle;
    infos[0].range = api::VK_SIZE_WHOLE;
    infos[1].buffer = b.handle;
    infos[1].range = api::VK_SIZE_WHOLE;
    infos[2].buffer = c.handle;
    infos[2].range = api::VK_SIZE_WHOLE;
    api::VkWriteDescriptorSet writes[3] = {};
    for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = api::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = descriptor_sets_[index];
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = api::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    fn_.UpdateDescriptorSets(device_, 3, writes, 0, nullptr);

    api::VkCommandBufferBeginInfo begin{};
    begin.sType = api::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = api::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (fn_.BeginCommandBuffer(command_buffer_, &begin) != api::VK_SUCCESS) return fail("vkBeginCommandBuffer failed");
    fn_.CmdBindPipeline(command_buffer_, api::VK_BIND_POINT_COMPUTE, pipelines_[index]);
    fn_.CmdBindDescriptorSets(command_buffer_, api::VK_BIND_POINT_COMPUTE, pipeline_layout_, 0, 1,
                              &descriptor_sets_[index], 0, nullptr);
    fn_.CmdPushConstants(command_buffer_, pipeline_layout_, api::VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         static_cast<uint32_t>(sizeof(PushParams)), &params);
    fn_.CmdDispatch(command_buffer_, groups, 1, 1);
    if (fn_.EndCommandBuffer(command_buffer_) != api::VK_SUCCESS) return fail("vkEndCommandBuffer failed");

    api::VkSubmitInfo submit{};
    submit.sType = api::VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command_buffer_;
    if (fn_.ResetFences(device_, 1, &fence_) != api::VK_SUCCESS) return fail("vkResetFences failed");
    if (fn_.QueueSubmit(queue_, 1, &submit, fence_) != api::VK_SUCCESS) return fail("vkQueueSubmit failed");
    if (fn_.WaitForFences(device_, 1, &fence_, 1u, ~0ull) != api::VK_SUCCESS) return fail("vkWaitForFences failed");
    return true;
}

bool Backend::gemv_f32(const float* weights, const float* x, float* y, uint32_t rows, uint32_t cols) {
    if (!device_) return fail("backend not initialised");
    if (!weights || !x || !y || rows == 0 || cols == 0) return fail("gemv_f32: empty operands");
    const uint64_t bytes = static_cast<uint64_t>(rows) * cols * sizeof(float);
    if (bytes > caps_.max_storage_range) return fail("gemv_f32: weight matrix exceeds maxStorageBufferRange");
    Buffer w{}, v{}, out{};
    bool ok = create_buffer(weights, bytes, w) && create_buffer(x, uint64_t(cols) * sizeof(float), v) &&
              create_buffer(nullptr, uint64_t(rows) * sizeof(float), out);
    if (ok) {
        PushParams params{};
        params.rows = rows;
        params.cols = cols;
        ok = dispatch(Kernel::GemvF32, w, v, out, groups_for(rows, kWorkgroupLanes), params);
        if (ok) std::memcpy(y, out.mapped, static_cast<size_t>(rows) * sizeof(float));
    }
    destroy_buffer(out);
    destroy_buffer(v);
    destroy_buffer(w);
    return ok;
}

bool Backend::gemv_q8_0(const uint8_t* blocks, const float* x, float* y, uint32_t rows, uint32_t cols) {
    if (!device_) return fail("backend not initialised");
    if (!blocks || !x || !y || rows == 0 || cols == 0) return fail("gemv_q8_0: empty operands");
    if (cols % 32u) return fail("gemv_q8_0: cols must be a multiple of the Q8_0 block size (32)");
    const uint64_t block_bytes = uint64_t(rows) * (cols / 32u) * 34u;
    if (block_bytes > caps_.max_storage_range) return fail("gemv_q8_0: weight blocks exceed maxStorageBufferRange");
    // The shader reads the 34-byte blocks through 32-bit words, so the upload is padded to a word
    // boundary: a word read that straddles the end of the buffer is zero-filled by the driver's
    // robustness rules and would corrupt the last block.
    const uint64_t padded_bytes = (block_bytes + 3u) & ~uint64_t{3};
    Buffer w{}, v{}, out{};
    bool ok = create_buffer(nullptr, padded_bytes, w);
    if (ok) {
        std::memcpy(w.mapped, blocks, static_cast<size_t>(block_bytes));
        std::memset(static_cast<uint8_t*>(w.mapped) + block_bytes, 0, static_cast<size_t>(padded_bytes - block_bytes));
        ok = create_buffer(x, uint64_t(cols) * sizeof(float), v) &&
             create_buffer(nullptr, uint64_t(rows) * sizeof(float), out);
    }
    if (ok) {
        PushParams params{};
        params.rows = rows;
        params.cols = cols;
        params.aux = cols / 32u;
        ok = dispatch(Kernel::GemvQ8, w, v, out, groups_for(rows, kWorkgroupLanes), params);
        if (ok) std::memcpy(y, out.mapped, static_cast<size_t>(rows) * sizeof(float));
    }
    destroy_buffer(out);
    destroy_buffer(v);
    destroy_buffer(w);
    return ok;
}

bool Backend::rmsnorm_f32(const float* x, const float* weight, float* y, uint32_t rows, uint32_t cols, float eps) {
    if (!device_) return fail("backend not initialised");
    if (!x || !weight || !y || rows == 0 || cols == 0) return fail("rmsnorm_f32: empty operands");
    Buffer in{}, w{}, out{};
    const uint64_t in_bytes = static_cast<uint64_t>(rows) * cols * sizeof(float);
    bool ok = create_buffer(x, in_bytes, in) && create_buffer(weight, uint64_t(cols) * sizeof(float), w) &&
              create_buffer(nullptr, in_bytes, out);
    if (ok) {
        PushParams params{};
        params.rows = rows;
        params.cols = cols;
        params.param = eps;
        ok = dispatch(Kernel::RmsNorm, in, w, out, rows, params);
        if (ok) std::memcpy(y, out.mapped, static_cast<size_t>(in_bytes));
    }
    destroy_buffer(out);
    destroy_buffer(w);
    destroy_buffer(in);
    return ok;
}

bool Backend::swiglu(const float* gate, const float* up, float* y, uint32_t count) {
    if (!device_) return fail("backend not initialised");
    if (!gate || !up || !y || count == 0) return fail("swiglu: empty operands");
    Buffer g{}, u{}, out{};
    const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(float);
    bool ok = create_buffer(gate, bytes, g) && create_buffer(up, bytes, u) && create_buffer(nullptr, bytes, out);
    if (ok) {
        PushParams params{};
        params.rows = count;
        ok = dispatch(Kernel::SwiGlu, g, u, out, groups_for(count, kWorkgroupLanes), params);
        if (ok) std::memcpy(y, out.mapped, static_cast<size_t>(bytes));
    }
    destroy_buffer(out);
    destroy_buffer(u);
    destroy_buffer(g);
    return ok;
}

bool Backend::softmax_f32(const float* x, float* y, uint32_t rows, uint32_t cols) {
    if (!device_) return fail("backend not initialised");
    if (!x || !y || rows == 0 || cols == 0) return fail("softmax_f32: empty operands");
    Buffer in{}, out{};
    const uint64_t bytes = static_cast<uint64_t>(rows) * cols * sizeof(float);
    bool ok = create_buffer(x, bytes, in) && create_buffer(nullptr, bytes, out);
    if (ok) {
        PushParams params{};
        params.rows = rows;
        params.cols = cols;
        ok = dispatch(Kernel::Softmax, in, in, out, rows, params);
        if (ok) std::memcpy(y, out.mapped, static_cast<size_t>(bytes));
    }
    destroy_buffer(out);
    destroy_buffer(in);
    return ok;
}

void Backend::shutdown() {
    if (device_) {
        fn_.DeviceWaitIdle(device_);
        for (auto& pipeline : pipelines_) {
            if (pipeline) fn_.DestroyPipeline(device_, pipeline, nullptr);
            pipeline = 0;
        }
        for (auto& set : descriptor_sets_)
            set = 0;
        if (descriptor_pool_) fn_.DestroyDescriptorPool(device_, descriptor_pool_, nullptr);
        descriptor_pool_ = 0;
        if (pipeline_layout_) fn_.DestroyPipelineLayout(device_, pipeline_layout_, nullptr);
        pipeline_layout_ = 0;
        if (set_layout_) fn_.DestroyDescriptorSetLayout(device_, set_layout_, nullptr);
        set_layout_ = 0;
        if (fence_) fn_.DestroyFence(device_, fence_, nullptr);
        fence_ = 0;
        if (command_pool_) fn_.DestroyCommandPool(device_, command_pool_, nullptr);
        command_pool_ = 0;
        command_buffer_ = 0;
        fn_.DestroyDevice(device_, nullptr);
        device_ = 0;
        queue_ = 0;
    }
    if (instance_) {
        fn_.DestroyInstance(instance_, nullptr);
        instance_ = 0;
    }
    physical_ = 0;
    if (library_) {
        dlclose(library_);
        library_ = nullptr;
    }
    fn_ = api::Fn{};
    error_.clear();
}

bool Backend::run(Kernel kernel, const void* a_data, uint64_t a_bytes, const void* b_data, uint64_t b_bytes, void* y,
                  uint64_t y_bytes, uint32_t invocations, const PushParams& params) {
    if (!available() || !invocations || !a_bytes || !b_bytes || !y_bytes) return fail("invalid dense dispatch");
    Buffer a, b, c;
    bool ok = create_buffer(a_data, a_bytes, a) && create_buffer(b_data, b_bytes, b) &&
              create_buffer(nullptr, y_bytes, c) && dispatch(kernel, a, b, c, (invocations - 1) / 64 + 1, params);
    if (ok) std::memcpy(y, c.mapped, y_bytes);
    destroy_buffer(c);
    destroy_buffer(b);
    destroy_buffer(a);
    return ok;
}
bool Backend::elementwise(const std::vector<float>& a, const std::vector<float>& b, std::vector<float>& y, bool mul) {
    if (a.empty() || b.empty() || a.size() > UINT32_MAX || a.size() % b.size()) return fail("elementwise dimensions");
    y.resize(a.size());
    PushParams p{uint32_t(a.size()), uint32_t(b.size()), uint32_t(mul)};
    return run(Kernel::Elementwise, a.data(), a.size() * 4, b.data(), b.size() * 4, y.data(), y.size() * 4, p.rows, p);
}
bool Backend::embed(const std::vector<uint32_t>& ids, const std::vector<float>& w, std::vector<float>& y,
                    uint32_t vocab, uint32_t width) {
    if (!vocab || !width || ids.empty() || uint64_t(vocab) * width != w.size() || ids.size() > UINT32_MAX / width)
        return fail("embedding dimensions");
    for (auto id : ids)
        if (id >= vocab) return fail("embedding token out of range");
    y.resize(ids.size() * width);
    PushParams p{uint32_t(ids.size()), width};
    return run(Kernel::Embed, ids.data(), ids.size() * 4, w.data(), w.size() * 4, y.data(), y.size() * 4,
               uint32_t(y.size()), p);
}
bool Backend::rope(const std::vector<float>& x, const std::vector<float>& angles, std::vector<float>& y, uint32_t rows,
                   uint32_t heads, uint32_t width, uint32_t rotary, bool split) {
    if (!rows || !heads || !width || !rotary || rotary % 2 || rotary > width ||
        uint64_t(rows) * heads * width != x.size() || x.size() > UINT32_MAX ||
        uint64_t(rows) * (rotary / 2) != angles.size())
        return fail("rope dimensions");
    y.resize(x.size());
    // cos/sin are evaluated here, in float exactly as ir/cpu.cpp does (std::cos/std::sin of the float angle), and the
    // shader only multiplies. GLSL sin()/cos() lower to the device's approximate transcendentals: on MI50/RADV
    // (v_sin_f32/v_cos_f32) their absolute error grows with the argument, and RoPE angles reach position * 1 rad, so
    // test_vk_dense failed at q.rope (1.3e-4 off at element 40) while llvmpipe (libm) passed.
    std::vector<float> cs(angles.size() * 2);
    for (size_t k = 0; k < angles.size(); ++k) {
        cs[2 * k] = std::cos(angles[k]);
        cs[2 * k + 1] = std::sin(angles[k]);
    }
    PushParams p{rows, width, rotary, uint32_t(split), 1};
    p.heads = heads;
    return run(Kernel::Rope, x.data(), x.size() * 4, cs.data(), cs.size() * 4, y.data(), y.size() * 4,
               uint32_t(y.size()), p);
}
bool Backend::attention(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                        std::vector<float>& y, uint32_t rows, uint32_t heads, uint32_t kh, uint32_t width,
                        uint32_t tokens, uint32_t offset, float scale, bool causal, uint32_t window,
                        const std::vector<float>& sinks) {
    if (!rows || !heads || !kh || heads % kh || !width || !tokens || offset > tokens || rows > tokens - offset ||
        uint64_t(rows) * heads * width != q.size() || uint64_t(tokens) * kh * width != k.size() ||
        k.size() != v.size() || q.size() > UINT32_MAX || k.size() > UINT32_MAX / 2 ||
        (!sinks.empty() && sinks.size() != heads) || !(scale > 0) || !std::isfinite(scale) || (window && !causal))
        return fail("attention dimensions/parameters");
    std::vector<float> kv = k;
    kv.insert(kv.end(), v.begin(), v.end());
    kv.insert(kv.end(), sinks.begin(), sinks.end());
    y.resize(q.size());
    PushParams p{rows, width, 0, 0, scale};
    p.heads = heads;
    p.kv_heads = kh;
    p.tokens = tokens;
    p.offset = offset;
    p.window = window;
    p.flags = uint32_t(causal) | (sinks.empty() ? 0 : 2);
    return run(Kernel::Attention, q.data(), q.size() * 4, kv.data(), kv.size() * 4, y.data(), y.size() * 4,
               uint32_t(y.size()), p);
}
bool Backend::kv_append(const std::vector<float>& old_data, const std::vector<float>& new_data, std::vector<float>& y) {
    if (new_data.empty() || old_data.size() > UINT32_MAX || new_data.size() > UINT32_MAX - old_data.size())
        return fail("cache dimensions");
    y.resize(old_data.size() + new_data.size());
    PushParams p{uint32_t(old_data.size()), uint32_t(new_data.size())};
    float dummy = 0;
    return run(Kernel::KvAppend, old_data.empty() ? &dummy : old_data.data(), std::max(size_t(1), old_data.size()) * 4,
               new_data.data(), new_data.size() * 4, y.data(), y.size() * 4, uint32_t(y.size()), p);
}
bool Backend::gemv_q4(const std::vector<uint8_t>& blocks, const float* x, float* y, uint32_t rows, uint32_t cols,
                      uint32_t format) {
    if (!rows || !cols || cols % 32 || format > 2 || uint64_t(rows) * (cols / 32) * 20 != blocks.size())
        return fail("Q4 dimensions/format");
    PushParams p{rows, cols, format};
    return run(Kernel::GemvQ4, blocks.data(), blocks.size(), x, uint64_t(cols) * 4, y, uint64_t(rows) * 4, rows, p);
}
} // namespace vj::vk
