// SPDX-License-Identifier: AGPL-3.0-only
#include "backends/vulkan/vk_api.hpp"

#include <dlfcn.h>

#include <cstring>

namespace vj::vk::api {
namespace {
template <typename FnPtr>
FnPtr symbol(void* library, const char* name) {
    void* handle = dlsym(library, name);
    FnPtr target = nullptr;
    static_assert(sizeof(target) == sizeof(handle), "function pointers are pointer sized here");
    std::memcpy(&target, &handle, sizeof(target));
    return target;
}
} // namespace

bool load(Fn& fn, void*& library, std::string& error) {
    library = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        const char* why = dlerror();
        error = std::string("no Vulkan loader (libvulkan.so.1): ") + (why ? why : "unknown");
        return false;
    }
    constexpr const char* names[] = {
        "vkCreateInstance", "vkDestroyInstance", "vkEnumeratePhysicalDevices",
        "vkGetPhysicalDeviceProperties", "vkGetPhysicalDeviceMemoryProperties",
        "vkGetPhysicalDeviceQueueFamilyProperties", "vkCreateDevice", "vkDestroyDevice",
        "vkGetDeviceQueue", "vkDeviceWaitIdle", "vkCreateBuffer", "vkDestroyBuffer",
        "vkGetBufferMemoryRequirements", "vkAllocateMemory", "vkFreeMemory", "vkBindBufferMemory",
        "vkMapMemory", "vkUnmapMemory", "vkCreateShaderModule", "vkDestroyShaderModule",
        "vkCreateDescriptorSetLayout", "vkDestroyDescriptorSetLayout", "vkCreateDescriptorPool",
        "vkDestroyDescriptorPool", "vkAllocateDescriptorSets", "vkUpdateDescriptorSets",
        "vkCreatePipelineLayout", "vkDestroyPipelineLayout", "vkCreateComputePipelines",
        "vkDestroyPipeline", "vkCreateCommandPool", "vkDestroyCommandPool",
        "vkAllocateCommandBuffers", "vkBeginCommandBuffer", "vkEndCommandBuffer",
        "vkCmdBindPipeline", "vkCmdBindDescriptorSets", "vkCmdPushConstants", "vkCmdDispatch",
        "vkCreateFence", "vkDestroyFence", "vkResetFences", "vkWaitForFences", "vkQueueSubmit",
    };
    void* table[sizeof(Fn) / sizeof(void*)];
    static_assert(sizeof(names) / sizeof(names[0]) == sizeof(Fn) / sizeof(void*),
                  "one symbol name per entry point, in declaration order");
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        table[i] = dlsym(library, names[i]);
        if (!table[i]) {
            error = std::string("libvulkan.so.1 is missing entry point ") + names[i];
            dlclose(library);
            library = nullptr;
            fn = Fn{};
            return false;
        }
    }
    std::memcpy(&fn, table, sizeof(fn));
    return true;
}
} // namespace vj::vk::api
