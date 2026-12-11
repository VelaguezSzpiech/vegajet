// SPDX-License-Identifier: AGPL-3.0-only
// Rig calibration: P2P write bandwidth over the peer-BAR AllReduce path (the transport decode uses), per ordered GPU
// pair, plus each card's local VRAM copy for reference. src copies a 4 MiB local buffer into dst's peer-mapped RX
// window (Device::ar_rx_base_va(dst, src)) kRepeats times in one batch; the copy is read back from dst and verified.
// GPU only, through the rig queue (VJ_ALLOW_GPU=1). Prints one JSON object.
#include "tests/bench_op_common.hpp"
#include <chrono>
#include <cstdio>

namespace {
using namespace vegajet;
using namespace vjbench;
struct CopyArgs { uint64_t dst, src, n_u32; };
constexpr uint64_t kBytes = 4ull << 20, kU32 = kBytes / 4;
constexpr int kRepeats = 100;

double copy_gbs(kfd::Device& dev, size_t src_gpu, const kfd::LoadedKernel& k, uint64_t dst_va, uint64_t src_va) {
    const CopyArgs a{dst_va, src_va, kU32};
    const auto run = [&](int n) {
        for (int i = 0; i < n; ++i)
            check(dev.enqueue_kernel(src_gpu, k, uint32_t(kU32), 1, 1, 256, 1, 1, &a, sizeof a), "enqueue");
        check(dev.submit_batch(src_gpu) && dev.wait_idle(src_gpu), "copy batch failed");
    };
    run(5);  // warm clocks and TLBs
    double best = 0;
    for (int trial = 0; trial < 3; ++trial) {
        const auto t0 = std::chrono::steady_clock::now();
        run(kRepeats);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        best = std::max(best, double(kBytes) * kRepeats / s / 1e9);
    }
    return best;
}
} // namespace

int main(int argc, char** argv) try {
    const auto dir = code_path(argc, argv);
    kfd::Device dev;
    std::string why;
    check(dev.init(0.125, 16, &why), why);
    const size_t n = dev.num_gpus();
    for (size_t g = 0; g < n; ++g) load(dev, dir + "/vj_kfd_base.hsaco", g);
    check(dev.allreduce_transport() == kfd::AllReduceTransport::PeerBarP2P, "peer-BAR P2P transport is not active");
    std::vector<uint64_t> src(n), local(n);
    std::vector<uint32_t> pattern(kU32);
    for (size_t g = 0; g < n; ++g) {
        src[g] = dev.vram_arena(g).alloc(kBytes);
        local[g] = dev.vram_arena(g).alloc(kBytes);
        for (uint64_t i = 0; i < kU32; ++i) pattern[i] = uint32_t(i * 2654435761u) ^ uint32_t(g * 0x9e3779b9u);
        put(dev, g, src[g], pattern);
    }
    std::printf("{\"bench\":\"p2p_bw\",\"bytes\":%llu,\"repeats\":%d,\"gpus\":[", (unsigned long long)kBytes, kRepeats);
    for (size_t g = 0; g < n; ++g) {
        const auto* k = dev.get_kernel(g, "kfd_memcpy_u32");
        check(k, "kfd_memcpy_u32 missing");
        const double bw = copy_gbs(dev, g, *k, local[g], src[g]);  // read + write: 2x bytes cross HBM
        std::printf("%s{\"gpu\":%zu,\"bdf\":\"%s\",\"unique_id\":\"%s\",\"local_copy_gbs\":%.1f}", g ? "," : "", g,
                    dev.devices()[g].bdf.c_str(), dev.devices()[g].unique_id_hex.c_str(), bw);
    }
    std::printf("],\"pairs\":[");
    bool first = true, all_ok = true;
    for (size_t s = 0; s < n; ++s)
        for (size_t d = 0; d < n; ++d) {
            if (s == d) continue;
            const uint64_t dst = dev.ar_rx_base_va(d, s);
            check(dst != 0, "no peer RX window");
            const auto* k = dev.get_kernel(s, "kfd_memcpy_u32");
            const double bw = copy_gbs(dev, s, *k, dst, src[s]);
            std::vector<uint32_t> back(kU32), want(kU32);
            check(dev.download_from_vram(d, back.data(), dst, kBytes), "peer readback");
            for (uint64_t i = 0; i < kU32; ++i) want[i] = uint32_t(i * 2654435761u) ^ uint32_t(s * 0x9e3779b9u);
            const bool ok = back == want;
            all_ok &= ok;
            std::printf("%s{\"src\":\"%s\",\"dst\":\"%s\",\"write_gbs\":%.2f,\"verified\":%s}", first ? "" : ",",
                        dev.devices()[s].bdf.c_str(), dev.devices()[d].bdf.c_str(), bw, ok ? "true" : "false");
            first = false;
        }
    std::printf("],\"verified\":%s}\n", all_ok ? "true" : "false");
    return all_ok ? 0 : 2;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 4; }
