// SPDX-License-Identifier: AGPL-3.0-only
// Contract-only fake device backend: exercises the real C wrapper, never /dev/kfd.
// This is not GPU execution or parity evidence.
#include "vegajet/kfd.h"
#include "core/kfd_device.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>

vj_kfd_buffer* mock_only_lease(vj_kfd_context*);
bool mock_only_remaining(vj_kfd_context*, uint32_t, uint64_t*);
bool mock_only_ledger_poisoned();

namespace {
bool allocate_ok = true, map_ok = true, submit_ok = true, wait_ok = true, release_ok = true, fail_after_bo = false;
bool loaded = false;
bool poisoned = false, poison_on_shutdown = false, refuse_on_shutdown = false;
uint64_t refusals = 0;
unsigned allocations = 0, frees = 0, submissions = 0, refused = 0, allocation_attempts = 0;
vegajet::kfd::LoadedKernel kernel;
bool init_ok = true;
std::vector<vegajet::kfd::DeviceInfo> mock_topology;
vegajet::kfd::DeviceInfo mk(uint32_t gpu, uint32_t loc, uint64_t vram, uint32_t p2p = 0, uint32_t domain = 0) {
    vegajet::kfd::DeviceInfo d;
    d.gpu_id = gpu; d.location_id = loc; d.domain = domain; d.simd_count = 60; d.vram_bytes = vram; d.p2p_links_count = p2p;
    return d;
}
const uint64_t kG = 1ULL << 30, kMiB = 1ULL << 20, kArena = 2 * kMiB, kReserve = kG, kMail = 16 * kMiB + 16384;
uint64_t rem_after(uint32_t loc) {
    vj_kfd_context* c = nullptr;
    mock_topology = {mk(1, loc, 32ULL << 30), mk(2, loc + 0x100, 32ULL << 30)};
    assert(vj_kfd_init(&c) == VJ_KFD_OK);
    uint64_t r = 0;
    assert(mock_only_remaining(c, 0, &r));
    assert(vj_kfd_shutdown(c) == VJ_KFD_OK);
    return r;
}
uint64_t rem(vj_kfd_context* c, uint32_t i) { uint64_t r = ~0ULL; assert(mock_only_remaining(c, i, &r)); return r; }
} // namespace
namespace vegajet::kfd {
Device::~Device() {
    shutdown();
}
bool Device::compiled_with_gpu() {
    return true;
}
std::vector<DeviceInfo> Device::scan_gfx906_topology() {
    return mock_topology;
}
bool Device::init(double, size_t, std::string*) {
    if (!init_ok) return false;
    devices_ = scan_gfx906_topology();
    return true;
}
bool Device::process_poisoned() { return poisoned; }
uint64_t Device::release_refusal_count() { return refusals; }
void Device::shutdown() {
    if (poison_on_shutdown) poisoned = true;
    if (refuse_on_shutdown) ++refusals;
    devices_.clear();
}
bool Device::alloc_vram(size_t, uint64_t bytes, uint32_t, KfdBuffer& b, bool) {
    ++allocation_attempts;
    if (!allocate_ok) return false;
    b.host_ptr = new unsigned char[bytes < 4096 ? bytes : 4096];   // size is only bookkeeping in the mock
    b.va = reinterpret_cast<uint64_t>(b.host_ptr);
    b.size = bytes;
    ++allocations;
    return !fail_after_bo;   // true to model "BO exists, then a later step (map) failed"
}
bool Device::alloc_userptr_pinned(uint64_t bytes, KfdBuffer& b, bool) {
    return alloc_vram(0, bytes, 0, b, true);
}
bool Device::map_to_gpus(const KfdBuffer&, const std::vector<uint32_t>&) {
    return map_ok;
}
bool Device::map_to_gpu(const KfdBuffer&, uint32_t) {
    return map_ok;
}
bool Device::release_buffer(KfdBuffer& b) {
    if (!release_ok) { ++refused; return false; }   // quarantined: the record and its pages are untouched
    if (b.host_ptr) {
        delete[] static_cast<unsigned char*>(b.host_ptr);
        ++frees;
    }
    b = {};
    return true;
}
void Device::free_buffer(KfdBuffer& b) { (void) release_buffer(b); }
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
    // Distinct physical identities (the old fake duplicated gpu_id and omitted locations).
    mock_topology = {mk(7, 0x100, 32 * kG), mk(8, 0x200, 32 * kG)};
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
    const unsigned attempts_before_budget = allocation_attempts;
    assert(vj_kfd_alloc(c, 0, 32ULL << 30, VJ_KFD_MEMORY_VRAM, &b) == VJ_KFD_OUT_OF_MEMORY && !b);
    assert(allocation_attempts == attempts_before_budget);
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
    // Refused release (ownership uncertain): lease, wrapper and record survive; nothing reports success.
    vj_kfd_context* c2 = nullptr;
    assert(vj_kfd_init(&c2) == VJ_KFD_OK);
    vj_kfd_buffer *r = nullptr, *lost = nullptr;
    assert(vj_kfd_alloc(c2, 0, 64, VJ_KFD_MEMORY_VRAM, &r) == VJ_KFD_OK && r);
    release_ok = false;
    assert(vj_kfd_free(c2, r) == VJ_KFD_IO_ERROR && refused == 1);   // not OK, not deleted
    assert(vj_kfd_shutdown(c2) == VJ_KFD_BUSY);                       // lease still held
    vj_kfd_buffer_info ri{};
    ri.struct_size = sizeof(ri);
    assert(vj_kfd_get_buffer_info(c2, r, &ri) == VJ_KFD_OK && ri.host_address == nullptr);   // still owned and valid
    unsigned before = frees, refused_before = refused;
    fail_after_bo = true;   // the BO exists, a later step failed, and the rollback release is refused too
    assert(vj_kfd_alloc(c2, 0, 64, VJ_KFD_MEMORY_VRAM, &lost) == VJ_KFD_IO_ERROR && !lost);
    assert(refused == refused_before + 1 && frees == before);   // retained, never freed or reported clean
    assert(vj_kfd_shutdown(c2) == VJ_KFD_BUSY);
    release_ok = true;
    assert(vj_kfd_alloc(c2, 0, 64, VJ_KFD_MEMORY_VRAM, &lost) == VJ_KFD_IO_ERROR && !lost && frees == before + 1);
    fail_after_bo = false;
    assert(vj_kfd_free(c2, r) == VJ_KFD_OK && frees == before + 2);  // verified release now succeeds
    // The failed allocation returned no handle, but its lease must still block shutdown by itself.
    assert(vj_kfd_shutdown(c2) == VJ_KFD_BUSY);
    auto* retained = mock_only_lease(c2);
    assert(retained && allocations == frees + 1);
    assert(vj_kfd_free(c2, retained) == VJ_KFD_OK);
    assert(vj_kfd_shutdown(c2) == VJ_KFD_OK && allocations == frees);
    for (int mode = 0; mode != 3; ++mode) {
        vj_kfd_context* ctx = nullptr;
        assert(vj_kfd_init(&ctx) == VJ_KFD_OK);
        vj_kfd_buffer* tmp = nullptr;
        assert(vj_kfd_alloc(ctx, 0, 64, VJ_KFD_MEMORY_VRAM, &tmp) == VJ_KFD_OK);
        assert(vj_kfd_free(ctx, tmp) == VJ_KFD_OK);
        poisoned = mode == 0;
        poison_on_shutdown = mode == 1;
        refuse_on_shutdown = mode == 2;
        assert(vj_kfd_shutdown(ctx) == VJ_KFD_IO_ERROR);
        // Shutdown failure must not invalidate the caller's context. Only the mock can clear poison.
        assert(vj_kfd_devices(ctx, nullptr, 0, &count) == VJ_KFD_OK && count == 2);
        poisoned = poison_on_shutdown = refuse_on_shutdown = false;
        assert(vj_kfd_alloc(ctx, 0, 64, VJ_KFD_MEMORY_VRAM, &tmp) == VJ_KFD_IO_ERROR && !tmp);
        assert(vj_kfd_shutdown(ctx) == VJ_KFD_OK);
    }
    // ======== H01 physical VRAM accounting (CPU mock; capacity is topology TOTAL, see kfd_capi.cpp) ========
    allocate_ok = true; fail_after_bo = false; release_ok = true;
    for (int drift = 0; drift < 5; ++drift) {
        const auto saved = mock_topology;
        vj_kfd_context* ctx = nullptr;
        vj_kfd_buffer* out = nullptr;
        assert(vj_kfd_init(&ctx) == VJ_KFD_OK);
        if (drift == 0) ++mock_topology[0].location_id;
        if (drift == 1) --mock_topology[0].vram_bytes;
        if (drift == 2) ++mock_topology[0].unique_id;
        if (drift == 3) mock_topology[0].bdf += "-changed";
        if (drift == 4) for (auto& card : mock_topology) card.p2p_links_count = 1;
        const auto attempts = allocation_attempts;
        assert(vj_kfd_alloc(ctx, 0, 1, VJ_KFD_MEMORY_VRAM, &out) == VJ_KFD_UNAVAILABLE);
        assert(!out && allocation_attempts == attempts);
        assert(vj_kfd_shutdown(ctx) == VJ_KFD_OK);
        mock_topology = saved;
    }
    {
        const uint64_t base = 32 * kG - kReserve - kArena;   // expected budget, computed independently of the code
        vj_kfd_context *a = nullptr, *other = nullptr;
        vj_kfd_buffer *x = nullptr, *y = nullptr, *h = nullptr, *z = nullptr;
        assert(vj_kfd_init(&a) == VJ_KFD_OK && vj_kfd_init(&other) == VJ_KFD_OK);
        assert(vj_kfd_alloc(a, 0, 1, VJ_KFD_MEMORY_HOST_PINNED, &h) == VJ_KFD_OK);
        assert(rem(a, 0) == base && rem(a, 1) == base);                    // host-pinned excluded from VRAM
        unsigned at = allocation_attempts;
        assert(vj_kfd_alloc(a, 0, base + 1, VJ_KFD_MEMORY_VRAM, &x) == VJ_KFD_OUT_OF_MEMORY && !x);
        assert(vj_kfd_alloc(a, 0, base + 4096, VJ_KFD_MEMORY_VRAM, &x) == VJ_KFD_OUT_OF_MEMORY && !x);
        assert(allocation_attempts == at && rem(a, 0) == base);            // allocator never reached
        assert(vj_kfd_alloc(a, 0, 1, VJ_KFD_MEMORY_VRAM, &x) == VJ_KFD_OK);   // 1 byte -> one page
        assert(rem(a, 0) == base - 4096 && rem(a, 1) == base);             // per-physical isolation
        at = allocation_attempts;
        assert(vj_kfd_alloc(a, 0, base - 4096 + 1, VJ_KFD_MEMORY_VRAM, &y) == VJ_KFD_OUT_OF_MEMORY && !y);
        assert(allocation_attempts == at);
        allocate_ok = false;                                              // clean allocator failure refunds
        assert(vj_kfd_alloc(a, 0, base - 4096, VJ_KFD_MEMORY_VRAM, &y) == VJ_KFD_IO_ERROR && !y);
        assert(allocation_attempts == at + 1 && rem(a, 0) == base - 4096);
        allocate_ok = true;
        assert(vj_kfd_alloc(a, 0, base - 4096, VJ_KFD_MEMORY_VRAM, &y) == VJ_KFD_OK && rem(a, 0) == 0);   // exact fit
        at = allocation_attempts;
        assert(vj_kfd_alloc(a, 0, 1, VJ_KFD_MEMORY_VRAM, &z) == VJ_KFD_OUT_OF_MEMORY && allocation_attempts == at);
        // foreign context cannot free/refund; refused release keeps the charge; double free is rejected
        assert(vj_kfd_free(other, y) == VJ_KFD_INVALID_ARGUMENT && rem(a, 0) == 0);
        release_ok = false;
        assert(vj_kfd_free(a, y) == VJ_KFD_IO_ERROR && rem(a, 0) == 0);
        release_ok = true;
        assert(vj_kfd_free(a, y) == VJ_KFD_OK && rem(a, 0) == base - 4096);
        assert(vj_kfd_free(a, y) == VJ_KFD_INVALID_ARGUMENT && rem(a, 0) == base - 4096);   // y is a dead pointer, never dereferenced as live
        // other context on the same physical devices pays its own arena from the shared ledger
        assert(vj_kfd_alloc(other, 1, 1, VJ_KFD_MEMORY_VRAM, &z) == VJ_KFD_OK);
        assert(rem(a, 1) == base - kArena - 4096 && rem(other, 1) == rem(a, 1) && rem(a, 0) == base - 4096 - kArena);
        // uncertain rollback: BO exists, rollback release refused -> charge retained, shutdown BUSY
        fail_after_bo = true; release_ok = false;
        assert(vj_kfd_alloc(a, 0, 64, VJ_KFD_MEMORY_VRAM, &y) == VJ_KFD_IO_ERROR && !y);
        assert(rem(a, 0) == base - 4096 - kArena - 4096);
        release_ok = true; fail_after_bo = false;
        assert(vj_kfd_shutdown(a) == VJ_KFD_BUSY);
        assert(vj_kfd_free(a, h) == VJ_KFD_OK && vj_kfd_free(a, x) == VJ_KFD_OK);
        assert(rem(a, 0) == base - kArena - 4096);                         // only the retained lease is still charged
        assert(vj_kfd_shutdown(a) == VJ_KFD_BUSY);                         // retained charge survives shutdown attempt
        vj_kfd_buffer* lease = mock_only_lease(a);
        assert(lease && vj_kfd_free(a, lease) == VJ_KFD_OK);
        assert(rem(a, 0) == base - kArena && rem(a, 1) == base - kArena - 4096);
        assert(vj_kfd_shutdown(a) == VJ_KFD_OK);                           // arena refunded after verified teardown
        assert(rem(other, 0) == base && rem(other, 1) == base - 4096);
        assert(vj_kfd_free(other, z) == VJ_KFD_OK && vj_kfd_shutdown(other) == VJ_KFD_OK);
        assert(!mock_only_ledger_poisoned());
    }
    // P2P mailbox charge: only with 2..4 devices that all report links.
    {
        mock_topology = {mk(7, 0x100, 32 * kG, 1), mk(8, 0x200, 32 * kG, 1)};
        vj_kfd_context* m = nullptr; vj_kfd_buffer* x = nullptr;
        assert(vj_kfd_init(&m) == VJ_KFD_OK && vj_kfd_alloc(m, 0, 1, VJ_KFD_MEMORY_VRAM, &x) == VJ_KFD_OK);
        const uint64_t base = 32 * kG - kReserve - kArena - kMail;
        assert(rem(m, 1) == base && rem(m, 0) == base - 4096);
        assert(vj_kfd_free(m, x) == VJ_KFD_OK && vj_kfd_shutdown(m) == VJ_KFD_OK);
        assert(rem_after(0x100) == 32 * kG - kReserve);                    // fully refunded
    }
    // Uncertain identity fails closed before any device init or allocation; nothing is charged.
    {
        const unsigned inits_guard = allocation_attempts;
        // Selection rejects a repeated physical location before the lazy allocation checks.
        mock_topology = {mk(7, 0x100, 32 * kG), mk(8, 0x100, 32 * kG)};
        vj_kfd_context* alias = nullptr;
        assert(vj_kfd_init(&alias) == VJ_KFD_INVALID_ARGUMENT && !alias);
        assert(allocation_attempts == inits_guard);
        std::vector<std::vector<vegajet::kfd::DeviceInfo>> bad = {
            {mk(7, 0x100, 32 * kG), mk(7, 0x200, 32 * kG)},                       // ambiguous gpu_id
            {mk(7, 0, 32 * kG), mk(8, 0x200, 32 * kG)},                           // unknown location
            {mk(7, 0x100, 0), mk(8, 0x200, 32 * kG)},                             // unknown capacity
            {mk(7, 0x100, kReserve), mk(8, 0x200, 32 * kG)},                      // nothing left after reserve
            {mk(7, 0x100, kReserve + kArena - 1), mk(8, 0x200, 32 * kG)},         // arena does not fit
        };
        auto d9 = mk(8, 0x200, 32 * kG); d9.bdf = "mock-shared-slot";
        auto d8 = mk(7, 0x100, 32 * kG); d8.bdf = d9.bdf;
        bad.push_back({d8, d9});                                                  // alias via PCI address
        auto u1 = mk(7, 0x100, 32 * kG), u2 = mk(8, 0x200, 32 * kG); u1.unique_id = u2.unique_id = 5;
        bad.push_back({u1, u2});                                                  // alias via unique id
        for (auto& t : bad) {
            mock_topology = t;
            vj_kfd_context* c = nullptr; vj_kfd_buffer *b = nullptr, *hb = nullptr;
            assert(vj_kfd_init(&c) == VJ_KFD_OK);
            assert(vj_kfd_alloc(c, 0, 64, VJ_KFD_MEMORY_VRAM, &b) == VJ_KFD_OUT_OF_MEMORY && !b);
            assert(vj_kfd_alloc(c, 0, 64, VJ_KFD_MEMORY_HOST_PINNED, &hb) == VJ_KFD_OUT_OF_MEMORY && !hb);
            assert(vj_kfd_shutdown(c) == VJ_KFD_OK);
        }
        assert(allocation_attempts == inits_guard);
    }
    // Aliased view in a second context vs a first: same physical (domain:location) shares one ledger entry,
    // and a conflicting capacity claim for it is refused rather than trusted.
    {
        mock_topology = {mk(7, 0x100, 32 * kG), mk(8, 0x200, 32 * kG)};
        vj_kfd_context *c1 = nullptr, *c2 = nullptr, *c3 = nullptr; vj_kfd_buffer* x = nullptr;
        assert(vj_kfd_init(&c1) == VJ_KFD_OK && vj_kfd_alloc(c1, 0, 4096, VJ_KFD_MEMORY_VRAM, &x) == VJ_KFD_OK);
        mock_topology = {mk(70, 0x100, 16 * kG)};                                // same location, different capacity
        assert(vj_kfd_init(&c2) == VJ_KFD_OK);
        vj_kfd_buffer* y = nullptr;
        assert(vj_kfd_alloc(c2, 0, 64, VJ_KFD_MEMORY_VRAM, &y) == VJ_KFD_OUT_OF_MEMORY && !y);
        mock_topology = {mk(71, 0x100, 32 * kG)};                                // same device via a different node id
        assert(vj_kfd_init(&c3) == VJ_KFD_OK);
        const uint64_t before = rem(c1, 0);
        vj_kfd_buffer* z = nullptr;
        assert(vj_kfd_alloc(c3, 0, 4096, VJ_KFD_MEMORY_VRAM, &z) == VJ_KFD_OK);
        assert(rem(c1, 0) == before - kArena - 4096);                            // alias charged against the same entry
        assert(vj_kfd_free(c3, z) == VJ_KFD_OK && vj_kfd_shutdown(c3) == VJ_KFD_OK && rem(c1, 0) == before);
        assert(vj_kfd_shutdown(c2) == VJ_KFD_OK);
        assert(vj_kfd_free(c1, x) == VJ_KFD_OK && vj_kfd_shutdown(c1) == VJ_KFD_OK);
        assert(!mock_only_ledger_poisoned());
    }
    // Device init failure: charge refunded when teardown is verified, retained (context dead) when it is not.
    {
        mock_topology = {mk(7, 0x100, 32 * kG), mk(8, 0x200, 32 * kG)};
        vj_kfd_context *c = nullptr, *probe = nullptr; vj_kfd_buffer* x = nullptr;
        assert(vj_kfd_init(&probe) == VJ_KFD_OK && vj_kfd_alloc(probe, 0, 4096, VJ_KFD_MEMORY_VRAM, &x) == VJ_KFD_OK);
        const uint64_t r0 = rem(probe, 1);
        assert(vj_kfd_init(&c) == VJ_KFD_OK);
        init_ok = false;
        vj_kfd_buffer* y = nullptr;
        assert(vj_kfd_alloc(c, 1, 64, VJ_KFD_MEMORY_VRAM, &y) == VJ_KFD_IO_ERROR && !y && rem(probe, 1) == r0);
        refuse_on_shutdown = true;                                                 // teardown refused: keep the charge
        assert(vj_kfd_alloc(c, 1, 64, VJ_KFD_MEMORY_VRAM, &y) == VJ_KFD_IO_ERROR && !y && rem(probe, 1) == r0 - kArena);
        refuse_on_shutdown = false; init_ok = true;
        assert(vj_kfd_alloc(c, 1, 64, VJ_KFD_MEMORY_VRAM, &y) == VJ_KFD_IO_ERROR && !y);   // dead context, no double charge
        assert(rem(probe, 1) == r0 - kArena);
        assert(vj_kfd_free(probe, x) == VJ_KFD_OK && vj_kfd_shutdown(probe) == VJ_KFD_OK);
        (void) vj_kfd_shutdown(c);   // unverified refusal count was consumed above; either result must not refund wrongly
        assert(!mock_only_ledger_poisoned());
    }
    std::puts("PASS KFD wrapper mock: ownership, sizing, mapping, launch/wait, retry, cleanup");
}
