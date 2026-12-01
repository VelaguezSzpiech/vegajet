// SPDX-License-Identifier: AGPL-3.0-only
// vj_cwsr_probe: forces one KFD queue preemption (CWSR context save/restore) while waves are resident, so a missing
// or unreachable trap handler shows up on demand instead of as a rare mid-run fault.
//
//   vj_cwsr_probe [--seconds S] [--trigger userptr|none]
//
// The first selected GPU gets one batch of back-to-back fill kernels (~S seconds, at most 1500). Two seconds in, the
// probe invalidates a registered USERPTR buffer (madvise(MADV_DONTNEED) on its pages): the MMU notifier makes
// KFD evict this process's queues, which saves the resident waves through the trap handler and restores them later.
// Pass: every dispatch completes, the queue goes idle, and the kernel log has no new amdgpu page fault (the caller
// checks the log; this tool prints the dispatch/idle result and exits 0/1). `--trigger none` is the control run.
// The device is chosen like every other tool: VJ_GPU_DEVICES (first entry).
#include "core/kfd_device.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <dirent.h>
#include <fstream>
#include <unistd.h>

namespace {
// Sum of this process's KFD eviction time over every GPU (sysfs proc/<pid>/stats_<gpuid>/evicted_ms): proves that a
// queue eviction (and with it a CWSR save/restore of resident waves) actually happened.
long long evicted_ms() {
    const std::string dir = "/sys/class/kfd/kfd/proc/" + std::to_string(::getpid());
    long long sum = -1;
    if (DIR* d = ::opendir(dir.c_str())) {
        while (dirent* e = ::readdir(d)) {
            if (std::strncmp(e->d_name, "stats_", 6) != 0) continue;
            std::ifstream f(dir + "/" + e->d_name + "/evicted_ms");
            long long v = 0;
            if (f >> v) sum = (sum < 0 ? 0 : sum) + v;
        }
        ::closedir(d);
    }
    return sum;
}
} // namespace

using namespace vegajet;

int main(int argc, char** argv) {
    double seconds = 20.0;
    std::string trigger = "userptr";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--seconds" && i + 1 < argc) seconds = std::atof(argv[++i]);
        else if (a == "--trigger" && i + 1 < argc) trigger = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s [--seconds S] [--trigger userptr|none]\n", argv[0]);
            return 2;
        }
    }
    if (trigger != "userptr" && trigger != "none") { std::fprintf(stderr, "unknown --trigger %s\n", trigger.c_str()); return 2; }
    if (!kfd::Device::compiled_with_gpu()) { std::fprintf(stderr, "vj_cwsr_probe SKIP: CPU build\n"); return 77; }

    kfd::Device rt;
    std::string err;
    if (!rt.init(4.5, 64, &err)) { std::fprintf(stderr, "vj_cwsr_probe FAIL: init: %s\n", err.c_str()); return 1; }
    const std::string base = kfd::resolve_hsaco_dir() + "/vj_kfd_base.hsaco";
    if (!rt.load_hsaco(0, base, &err)) { std::fprintf(stderr, "vj_cwsr_probe FAIL: %s: %s\n", base.c_str(), err.c_str()); return 1; }
    const kfd::LoadedKernel* fill = rt.get_kernel(0, "kfd_soak_fill_u32x4");
    if (!fill) { std::fprintf(stderr, "vj_cwsr_probe FAIL: kfd_soak_fill_u32x4 missing\n"); return 1; }

    constexpr uint64_t kChunk = 2ULL << 30;  // 2 GiB per fill: a few ms each on an MI50
    const uint64_t dst = rt.vram_arena(0).alloc(kChunk, 2ULL << 20);
    if (!dst) { std::fprintf(stderr, "vj_cwsr_probe FAIL: VRAM alloc\n"); return 1; }
    kfd::KfdBuffer up;
    if (!rt.alloc_userptr_pinned(1ULL << 20, up, false)) { std::fprintf(stderr, "vj_cwsr_probe FAIL: userptr alloc\n"); return 1; }
    std::memset(up.host_ptr, 0x5a, up.size);

    struct FillArgs { uint64_t dst; uint64_t n_vec; uint32_t seed; uint32_t pad; };
    // One batch per queue may be outstanding: enqueue the whole load as one batch (~5 ms per 2 GiB fill), submit it,
    // trigger the preemption while it runs, then wait for idle.
    const uint32_t n = static_cast<uint32_t>(std::max(1.0, seconds / 0.005));
    const uint32_t batch = std::min<uint32_t>(n, 1500u);
    bool dispatch_ok = true;
    uint32_t issued = 0;
    for (uint32_t i = 0; i < batch && dispatch_ok; ++i) {
        const FillArgs fa{dst, kChunk / 16ULL, i + 1u, 0u};
        dispatch_ok = rt.enqueue_kernel(0, *fill, 240u * 256u, 1, 1, 256, 1, 1, &fa, sizeof(fa), true);
        issued += dispatch_ok ? 1u : 0u;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    const long long ev0 = evicted_ms();
    dispatch_ok = dispatch_ok && rt.submit_batch(0);
    std::this_thread::sleep_for(std::chrono::milliseconds(2000));
    if (dispatch_ok && trigger == "userptr") {
        // Drop the pages under the registered USERPTR BO: amdgpu's MMU notifier evicts this process's queues
        // (CWSR save of the resident fill waves); touching the pages again lets KFD revalidate and restore them.
        (void) ::munlock(up.host_ptr, up.size);
        const int rc = ::madvise(up.host_ptr, up.size, MADV_DONTNEED);
        std::printf("vj_cwsr_probe: invalidated USERPTR pages at t=%.2fs (madvise rc=%d)\n", elapsed(), rc);
        std::memset(up.host_ptr, 0xa5, up.size);
    }
    const bool idle = dispatch_ok && rt.wait_idle(0, 120000000ULL);
    const long long ev1 = evicted_ms();
    std::printf("vj_cwsr_probe: trigger=%s dispatches=%u dispatch_ok=%d idle=%d elapsed=%.2fs evicted_ms %lld -> %lld\n",
                trigger.c_str(), issued, dispatch_ok ? 1 : 0, idle ? 1 : 0, elapsed(), ev0, ev1);
    rt.free_buffer(up);
    return idle ? 0 : 1;
}
