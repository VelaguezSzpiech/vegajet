#include "kfd_runtime.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace mi50;

int main(int argc, char** argv) {
    bool full_soak = false;
    uint32_t peak_iters = 20;
    size_t fill_mib = 4;
    bool post_fill_probe = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--soak") == 0) full_soak = true;
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) peak_iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--fill-chunk-mib") == 0 && i + 1 < argc) fill_mib = std::strtoul(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--post-fill-probe") == 0) post_fill_probe = true;
        else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) setenv("MI50_KFD_DEVICE", argv[++i], 1);
        else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("usage: hbm2_arena_soak [--soak] [--iters N] [--device IDX]\n"
                        "  --soak        fill the 28.5 GiB arena with a pseudo-random pattern first (4 full passes instead of 2)\n"
                        "  --iters N     512 MiB peak-pass iterations (default 20)\n"
                        "  --fill-chunk-mib N  --soak fill copy size per dispatch (default 4)\n"
                        "  --post-fill-probe  after the fill, dispatch one 4 KiB kfd_memcpy_u32 before the stream kernel\n"
                        "  --device IDX  run on one KFD gfx906 GPU only (scan order, = MI50_KFD_DEVICE); default all\n"
                        "  -h, --help    print this and exit without touching any GPU\n");
            return 0;
        } else { std::fprintf(stderr, "unknown argument: %s (see --help)\n", argv[i]); return 2; }
    }

    KfdRuntime rt;
    if (!rt.init(30.0, 64)) {
        std::fprintf(stderr, "FATAL: KfdRuntime::init(30.0, 64) failed\n");
        return 1;
    }
    for (size_t g = 0; g < rt.num_gpus(); ++g) {
        if (!rt.load_hsaco(g, "build/mi50_megakernel.hsaco")) {
            std::fprintf(stderr, "FATAL: load_hsaco(build/mi50_megakernel.hsaco) failed on GPU %zu\n", g);
            return 1;
        }
    }

    // 2026-11-26: never abort with work queued. On any failure, keep waiting for every queue to drain
    // (up to ~60 s each, reporting progress), then return non-zero through normal teardown.
    auto fail = [&](const char* what) -> int {
        std::fprintf(stderr, "[soak] FAILED: %s -- draining all queues before exit\n", what);
        for (size_t g = 0; g < rt.num_gpus(); ++g) {
            bool drained = false;
            for (int t = 0; t < 6 && !drained; ++t) drained = rt.wait_idle(g, 10000000ULL);
            std::fprintf(stderr, "[soak] GPU %zu %s\n", g, drained ? "drained" : "STILL BUSY after 60 s extra wait");
        }
        return 4;
    };

    const size_t chunk = 512ULL * 1024 * 1024; // 512 MiB
    const uint64_t n_vec4 = chunk / 16ULL;
    const uint32_t grid = 60 * 8 * 256;
    const size_t n_chunks = 57; // 28.5 GiB
    const size_t total_bytes = n_chunks * chunk;

    std::vector<uint64_t> base(rt.num_gpus(), 0), sink(rt.num_gpus(), 0);
    for (size_t g = 0; g < rt.num_gpus(); ++g) {
        base[g] = rt.vram_arena(g).alloc(total_bytes, 2 * 1024 * 1024);
        sink[g] = rt.vram_arena(g).alloc(4096 * 4, 256);
        if (!base[g] || !sink[g]) return fail("arena alloc");
    }

    // Fill first 4 MiB with non-zero pattern and replicate across 28.5 GiB in safe 4 MiB steps when --soak is set
    if (full_soak) {
        const size_t seed_bytes = 4ULL * 1024 * 1024;
        const size_t step_bytes = (fill_mib ? fill_mib : 4) * 1024ULL * 1024ULL;
        std::vector<uint32_t> pat(seed_bytes / 4);
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = static_cast<uint32_t>(i * 2654435761u ^ 0xA5A55A5Au);
        for (size_t g = 0; g < rt.num_gpus(); ++g) {
            if (!rt.upload_to_vram(g, base[g], pat.data(), seed_bytes)) return fail("seed upload");
            const auto* km = rt.get_kernel(g, "kfd_memcpy_u32");
            if (!km) return fail("kfd_memcpy_u32 missing");
            size_t n_fill = 0;
            for (size_t off = seed_bytes; off < total_bytes; off += 0) {
                // copy [base, base+cb) -> [base+off, ...): cb <= off (already filled), doubles up to step_bytes
                size_t cb = std::min({step_bytes, off, total_bytes - off});
                struct MKA { uint64_t dst, src, n; } mka{base[g] + off, base[g], cb / 4};
                uint32_t gx = static_cast<uint32_t>(((mka.n + 255ULL) / 256ULL) * 256ULL);
                if (!rt.dispatch_sync(g, *km, gx, 1, 1, 256, 1, 1, &mka, sizeof(mka))) return fail("fill dispatch");
                off += cb; ++n_fill;
            }
            std::fprintf(stderr, "[soak] GPU %zu fill: %zu dispatches of <=%zu MiB\n", g, n_fill, step_bytes >> 20);
            if (post_fill_probe) {
                struct MKA { uint64_t dst, src, n; } pa{sink[g], base[g], 1024};
                if (!rt.dispatch_sync(g, *km, 1024, 1, 1, 256, 1, 1, &pa, sizeof(pa))) return fail("post-fill memcpy probe");
                std::fprintf(stderr, "[soak] GPU %zu post-fill memcpy probe OK\n", g);
            }
        }
    }

    auto bench_chunk = [&](size_t g, uint64_t va, uint64_t nv4, uint32_t iters) -> double {
        const auto* k = rt.get_kernel(g, "hbm2_stream_bw_kernel");
        struct KA { uint64_t src, dst, n_vec4; uint32_t iters; };
        KA kw{va, sink[g], nv4, 2};
        if (!rt.dispatch_sync(g, *k, grid, 1, 1, 256, 1, 1, &kw, sizeof(kw))) return -1.0;
        KA ka{va, sink[g], nv4, iters};
        auto t0 = std::chrono::steady_clock::now();
        if (!rt.dispatch_sync(g, *k, grid, 1, 1, 256, 1, 1, &ka, sizeof(ka))) return -1.0;
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        return (static_cast<double>(nv4) * 16.0 * iters) / (sec * 1e9);
    };

    for (size_t g = 0; g < rt.num_gpus(); ++g) {
        double bw_512 = bench_chunk(g, base[g], n_vec4, peak_iters);
        if (bw_512 < 0) return fail("bench dispatch (512 MiB warm-up or timed pass)");
        double bw_full = bench_chunk(g, base[g], total_bytes / 16ULL, full_soak ? 4 : 2);
        if (bw_full < 0) return fail("bench dispatch (full-arena pass)");
        std::printf("[HBM2-BW] GPU[%zu] glc=1 slc=1 | 512MiB=%.2f GB/s | full28.5GiB=%.2f GB/s\n",
                    g, bw_512, bw_full);
    }

    // Parallel dual-GPU full-arena streaming test
    {
        struct KA { uint64_t src, dst, n_vec4; uint32_t iters; };
        const uint32_t iters = full_soak ? 4 : 2;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t g = 0; g < rt.num_gpus(); ++g) {
            const auto* k = rt.get_kernel(g, "hbm2_stream_bw_kernel");
            KA ka{base[g], sink[g], total_bytes / 16ULL, iters};
            if (!rt.dispatch_async(g, *k, grid, 1, 1, 256, 1, 1, &ka, sizeof(ka))) return fail("parallel dispatch");
        }
        for (size_t g = 0; g < rt.num_gpus(); ++g) if (!rt.wait_idle(g)) return fail("parallel wait");
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double agg = (static_cast<double>(total_bytes) * iters * rt.num_gpus()) / (sec * 1e9);
        std::printf("[HBM2-BW] AGGREGATE %zu-GPU simultaneous 28.5GiB/GPU: %.2f GB/s\n", rt.num_gpus(), agg);
    }

    return 0;
}
