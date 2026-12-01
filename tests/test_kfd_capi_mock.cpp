// SPDX-License-Identifier: AGPL-3.0-only
// Contract-only fake device backend: exercises the real C wrapper, never /dev/kfd.
// This is not GPU execution or parity evidence.
#include "vegajet/kfd.h"
#include "core/kfd_device.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>

namespace {
bool allocate_ok = true, map_ok = true, submit_ok = true, wait_ok = true;
bool loaded = false;
unsigned allocations = 0, frees = 0, submissions = 0;
vegajet::kfd::LoadedKernel kernel;
} // namespace
namespace vegajet::kfd {
Device::~Device() {
    shutdown();
}
bool Device::compiled_with_gpu() {
    return true;
}
std::vector<DeviceInfo> Device::scan_gfx906_topology() {
    DeviceInfo d;
    d.gpu_id = 7;
    d.simd_count = 60;
    d.vram_bytes = 32ULL << 30;
    return {d, d};
}
bool Device::init(double, size_t, std::string*) {
    devices_ = scan_gfx906_topology();
    return true;
}
void Device::shutdown() {
    devices_.clear();
}
bool Device::alloc_vram(size_t, uint64_t bytes, uint32_t, KfdBuffer& b, bool) {
    if (!allocate_ok) return false;
    b.host_ptr = new unsigned char[bytes];
    b.va = reinterpret_cast<uint64_t>(b.host_ptr);
    b.size = bytes;
    ++allocations;
    return true;
}
bool Device::alloc_userptr_pinned(uint64_t bytes, KfdBuffer& b, bool) {
    return alloc_vram(0, bytes, 0, b, true);
}
bool Device::map_to_gpus(const KfdBuffer&, const std::vector<uint32_t>&) {
    return map_ok;
}
void Device::free_buffer(KfdBuffer& b) {
    if (b.host_ptr) {
        delete[] static_cast<unsigned char*>(b.host_ptr);
        ++frees;
    }
    b = {};
}
bool Device::load_hsaco(size_t, const std::string&, std::string*) {
    loaded = true;
    kernel.max_flat_workgroup_size = 256;
    return true;
}
const LoadedKernel* Device::get_kernel(size_t, const std::string& name) const {
    return loaded && name == "unit_test" ? &kernel : nullptr;
}
bool Device::enqueue_kernel(size_t, const LoadedKernel&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                            const void*, size_t, bool, uint32_t) {
    return true;
}
bool Device::submit_batch(size_t) {
    ++submissions;
    return submit_ok;
}
bool Device::wait_idle(size_t, uint64_t) {
    return wait_ok;
}
} // namespace vegajet::kfd
int main() {
    unsetenv("VJ_GPU_DEVICES");
    vj_kfd_context *c = nullptr, *foreign = nullptr;
    assert(vj_kfd_init(&c) == VJ_KFD_OK);
    assert(vj_kfd_init(&foreign) == VJ_KFD_OK);
    vj_kfd_device_info info[2] = {};
    uint32_t count = 0;
    assert(vj_kfd_devices(c, info, 1, &count) == VJ_KFD_INVALID_ARGUMENT && count == 2);
    assert(info[0].gpu_id == 0);
    assert(vj_kfd_devices(c, info, 2, &count) == VJ_KFD_INVALID_ARGUMENT);
    info[0].struct_size = sizeof(info[0]);
    info[1].struct_size = sizeof(info[1]);
    assert(vj_kfd_devices(c, info, 2, &count) == VJ_KFD_OK && count == 2 && info[0].gpu_id == 7);
    vj_kfd_buffer *b = nullptr, *host = nullptr;
    assert(vj_kfd_alloc(c, 9, 64, VJ_KFD_MEMORY_VRAM, &b) == VJ_KFD_INVALID_ARGUMENT);
    assert(vj_kfd_alloc(c, 0, UINT64_MAX - 4095, VJ_KFD_MEMORY_VRAM, &b) == VJ_KFD_INVALID_ARGUMENT && !b);
    allocate_ok = false;
    assert(vj_kfd_alloc(c, 0, 64, VJ_KFD_MEMORY_VRAM, &b) == VJ_KFD_IO_ERROR && !b);
    allocate_ok = true;
    assert(vj_kfd_alloc(c, 0, 64, VJ_KFD_MEMORY_VRAM, &b) == VJ_KFD_OK && b);
    assert(vj_kfd_shutdown(c) == VJ_KFD_BUSY);
    assert(vj_kfd_free(foreign, b) == VJ_KFD_INVALID_ARGUMENT);
    vj_kfd_buffer_info bi = {};
    assert(vj_kfd_get_buffer_info(c, b, &bi) == VJ_KFD_INVALID_ARGUMENT);
    struct Extended {
        vj_kfd_buffer_info base;
        uint64_t sentinel;
    } extended{};
    extended.base.struct_size = sizeof(extended);
    extended.sentinel = 123;
    assert(vj_kfd_get_buffer_info(c, b, &extended.base) == VJ_KFD_OK);
    assert(extended.base.bytes == 4096 && !extended.base.host_address && extended.sentinel == 123);
    map_ok = false;
    assert(vj_kfd_map(c, b, 0) == VJ_KFD_OK); // already mapped
    assert(vj_kfd_map(c, b, 1) == VJ_KFD_IO_ERROR);
    map_ok = true;
    assert(vj_kfd_map(c, b, 1) == VJ_KFD_OK);
    assert(vj_kfd_alloc(c, 1, 64, VJ_KFD_MEMORY_HOST_PINNED, &host) == VJ_KFD_OK);
    bi.struct_size = sizeof(bi);
    assert(vj_kfd_get_buffer_info(c, host, &bi) == VJ_KFD_OK && bi.host_address);
    vj_kfd_queue *q = nullptr, *duplicate = nullptr;
    assert(vj_kfd_queue_create(c, 0, &q) == VJ_KFD_OK && q);
    assert(vj_kfd_queue_create(c, 0, &duplicate) == VJ_KFD_BUSY && !duplicate);
    assert(vj_kfd_wait(c, q, 0) == VJ_KFD_OK);
    assert(vj_kfd_wait(foreign, q, 0) == VJ_KFD_INVALID_ARGUMENT);
    vj_kfd_dispatch d{};
    assert(vj_kfd_launch(c, q, &d) == VJ_KFD_INVALID_ARGUMENT);
    d.struct_size = sizeof(d);
    d.kernel_name = "unit_test";
    d.grid[0] = 64;
    d.grid[1] = d.grid[2] = 1;
    d.block[0] = 64;
    d.block[1] = d.block[2] = 1;
    assert(vj_kfd_launch(c, q, &d) == VJ_KFD_NOT_FOUND);
    assert(vj_kfd_load_code_object(c, 0, "unit_test.hsaco") == VJ_KFD_OK);
    d.reserved = 1;
    assert(vj_kfd_launch(c, q, &d) == VJ_KFD_INVALID_ARGUMENT);
    d.reserved = 0;
    d.block[0] = 512;
    assert(vj_kfd_launch(c, q, &d) == VJ_KFD_INVALID_ARGUMENT);
    d.block[0] = 64;
    d.kernarg_bytes = 1;
    assert(vj_kfd_launch(c, q, &d) == VJ_KFD_INVALID_ARGUMENT);
    d.kernarg_bytes = 0;
    d.dynamic_lds_bytes = 65537;
    assert(vj_kfd_launch(c, q, &d) == VJ_KFD_INVALID_ARGUMENT);
    d.dynamic_lds_bytes = 0;
    assert(vj_kfd_launch(c, q, &d) == VJ_KFD_OK);
    assert(vj_kfd_launch(c, q, &d) == VJ_KFD_BUSY);
    assert(vj_kfd_free(c, b) == VJ_KFD_BUSY);
    assert(vj_kfd_map(c, b, 1) == VJ_KFD_BUSY);
    assert(vj_kfd_queue_destroy(c, q) == VJ_KFD_BUSY);
    assert(vj_kfd_load_code_object(c, 0, "unit_test.hsaco") == VJ_KFD_BUSY);
    wait_ok = false;
    assert(vj_kfd_wait(c, q, 0) == VJ_KFD_TIMEOUT);
    assert(vj_kfd_free(c, b) == VJ_KFD_BUSY);
    wait_ok = true;
    assert(vj_kfd_wait(c, q, 1000) == VJ_KFD_OK);
    submit_ok = false;
    assert(vj_kfd_launch(c, q, &d) == VJ_KFD_IO_ERROR);
    assert(vj_kfd_free(c, b) == VJ_KFD_BUSY);
    assert(vj_kfd_wait(c, q, 0) == VJ_KFD_IO_ERROR);
    submit_ok = true;
    assert(vj_kfd_wait(c, q, 1000) == VJ_KFD_OK);
    assert(submissions == 4);
    assert(vj_kfd_free(c, b) == VJ_KFD_OK);
    assert(vj_kfd_free(c, host) == VJ_KFD_OK);
    assert(vj_kfd_queue_destroy(c, q) == VJ_KFD_OK);
    assert(vj_kfd_shutdown(c) == VJ_KFD_OK);
    assert(vj_kfd_shutdown(foreign) == VJ_KFD_OK);
    assert(allocations == frees);
    std::puts("PASS KFD wrapper mock: ownership, sizing, mapping, launch/wait, retry, cleanup");
}
