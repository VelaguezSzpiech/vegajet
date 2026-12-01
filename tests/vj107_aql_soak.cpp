// SPDX-License-Identifier: AGPL-3.0-only
// Owner-only GPU test. Invoke exclusively through tools/rig_queue.sh.
#include "core/kfd_device.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {
[[noreturn]] void fail(const char* operation) {
    std::fprintf(stderr, "FAIL VJ-107 AQL soak: %s (queue may still be live)\n", operation);
    std::fflush(stderr);
    // A failed/timeout wait is not completion: do not free borrowed buffers.
    std::_Exit(1);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: vj107_aql_soak BASE.hsaco (inside rig_queue)\n");
        return 2;
    }
    vegajet::kfd::Device device;
    std::string err;
    if (!device.init(0.125, 1, &err) || device.num_gpus() != 1 || !device.load_hsaco(0, argv[1], &err)) {
        std::fprintf(stderr, "FAIL VJ-107 AQL soak init/load: %s; select exactly one GPU\n", err.c_str());
        return 1;
    }
    const auto* kernel = device.get_kernel(0, "kfd_memset_u32");
    if (!kernel) fail("missing kfd_memset_u32");
    constexpr uint32_t count = 10000;
    vegajet::kfd::KfdBuffer output;
    if (!device.alloc_userptr_pinned(65536, output)) fail("alloc output");
    auto* words = static_cast<uint32_t*>(output.host_ptr);
    std::fill_n(words, count, 0u);
    for (uint32_t done = 0; done < count;) {
        // 2047 dispatches fit the 2048 kernarg slots but force the 2048-packet
        // ring's keep_free=2 guard to publish before submit_batch can run.
        const uint32_t batch = std::min(2047u, count - done);
        for (uint32_t i = done; i < done + batch; ++i) {
            struct Args {
                uint64_t dst;
                uint32_t value;
                uint32_t pad;
                uint64_t n;
            };
            const Args args{output.va + sizeof(uint32_t) * i, i ^ 0xa5a55a5au, 0, 1};
            if (!device.enqueue_kernel(0, *kernel, 256, 1, 1, 256, 1, 1, &args, sizeof(args))) fail("enqueue");
        }
        if (!device.submit_batch(0) || !device.wait_idle(0, 5000000)) fail("submit/wait");
        for (uint32_t i = done; i < done + batch; ++i)
            if (words[i] != (i ^ 0xa5a55a5au)) fail("output mismatch");
        done += batch;
    }
    device.free_buffer(output);
    std::puts("PASS VJ-107 AQL soak: 10000 dispatches, ring-full publication, output verified");
}
