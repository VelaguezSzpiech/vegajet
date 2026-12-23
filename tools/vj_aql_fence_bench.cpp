// SPDX-License-Identifier: AGPL-3.0-only
// Live GPU diagnostic only. A zero-length memset executes one wave, no stores.
#include "core/kfd_runtime.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

using namespace vegajet::kfd;

int main(int argc, char** argv) try {
    if (argc != 3 || std::strcmp(argv[1], "--run-gpu")) {
        std::fprintf(stderr, "usage: vj_aql_fence_bench --run-gpu BUILD/hsaco\n");
        return 2;
    }
    auto env = [](const char* key, bool on) {
        if (setenv(key, on ? "1" : "0", 1)) throw std::runtime_error(key);
    };
    env("VJ_GPU_DEVICES", false); // physical enumeration index 0
    env("VJ_AQL_PREBAKED", true);
    env("VJ_AQL_STRICT_AGENT", true);
    env("VJ_AQL_ACQ_NONE_BAR0", false);
    Runtime rt;
    std::string err;
    if (!rt.init(0.5, 16, &err) || rt.num_gpus() != 1 ||
        !rt.load_hsaco(0, std::string(argv[2]) + "/vj_kfd_base.hsaco", &err))
        throw std::runtime_error("card 0 setup: " + err);
    struct Args { uint64_t dst; uint32_t val, pad; uint64_t count; } args{rt.vram_arena(0).alloc(256, 256), 0, 0, 0};
    static_assert(sizeof(Args) == 24);
    AqlPrebakedDispatch d{};
    d.kernel = rt.get_kernel(0, "kfd_memset_u32");
    if (!args.dst || !d.kernel) throw std::runtime_error("missing scratch or memset kernel");
    d.grid_x = d.block_x = 64;
    d.kernargs = &args;
    d.kernarg_bytes = sizeof(args);
    constexpr size_t n = 600;
    struct Mode { bool acq_none, rel_none, barrier; };
    constexpr Mode modes[] = {{false,false,true}, {false,true,true}, {true,false,true},
                              {true,true,true}, {true,true,false}};
    std::puts("Median submit + wait; packet 0 retains SYSTEM acquire and barrier; completion SYSTEM/SYSTEM");
    for (auto m : modes) {
        env("VJ_AQL_ACQ_NONE", m.acq_none);
        env("VJ_AQL_RELEASE_NONE", m.rel_none);
        rt.invalidate_prebaked(0);
        d.barrier = m.barrier;
        const std::vector<AqlPrebakedDispatch> batch(n, d);
        auto run = [&] {
            using Clock = std::chrono::steady_clock;
            const auto start = Clock::now();
            if (rt.submit_prebaked(0, batch, &err) != PrebakedStatus::Submitted || !rt.wait_idle(0))
                throw std::runtime_error("submit/wait: " + err);
            return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        };
        run(); // bake and warm up
        std::array<double, 21> samples{};
        for (auto& us : samples) us = run();
        std::sort(samples.begin(), samples.end());
        const double us = samples[samples.size()/2];
        std::printf("%s/%s barrier=%d  %.3f us/dispatch  %.3f ms/600\n", m.acq_none ? "NONE" : "AGENT",
                    m.rel_none ? "NONE" : "AGENT", int(m.barrier), us/n, us/1000);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "vj_aql_fence_bench: %s\n", e.what());
    return 1;
}
