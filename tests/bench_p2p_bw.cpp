// SPDX-License-Identifier: AGPL-3.0-only
// Rig calibration, measured WARM: every card first streams copies concurrently for VJ_BENCH_PREWARM_S seconds
// (default 30) so clocks, HBM and VR temperatures reach their working steady state; each figure is then the median of
// 7 timed trials after a 1 s per-measurement warm-up. Reports each card's local VRAM copy and the P2P write bandwidth
// over the peer-BAR AllReduce path (the transport decode uses) per ordered pair: src copies a 4 MiB local buffer into
// dst's peer-mapped RX window, which is read back from dst and verified. GPU only, through the rig queue.
#include "tests/bench_op_common.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>

namespace {
using namespace vegajet;
using namespace vjbench;
struct CopyArgs { uint64_t dst, src, n_u32; };
constexpr uint64_t kBytes = 4ull << 20, kU32 = kBytes / 4;
constexpr int kRepeats = 100, kTrials = 7;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

void enqueue_copies(kfd::Device& dev, size_t gpu, const kfd::LoadedKernel& k, const CopyArgs& a, int n) {
    for (int i = 0; i < n; ++i)
        check(dev.enqueue_kernel(gpu, k, uint32_t(kU32), 1, 1, 256, 1, 1, &a, sizeof a), "enqueue");
    check(dev.submit_batch(gpu), "copy batch submit failed");
}

double copy_gbs(kfd::Device& dev, size_t src_gpu, const kfd::LoadedKernel& k, uint64_t dst_va, uint64_t src_va) {
    const CopyArgs a{dst_va, src_va, kU32};
    const auto run = [&](int n) {
        enqueue_copies(dev, src_gpu, k, a, n);
        check(dev.wait_idle(src_gpu), "copy batch failed");
    };
    for (const auto t0 = Clock::now(); seconds_since(t0) < 1.0;) run(20);  // per-measurement warm-up
    std::vector<double> gbs;
    for (int trial = 0; trial < kTrials; ++trial) {
        const auto t0 = Clock::now();
        run(kRepeats);
        gbs.push_back(double(kBytes) * kRepeats / seconds_since(t0) / 1e9);
    }
    std::sort(gbs.begin(), gbs.end());
    return gbs[kTrials / 2];
}

double temp_c(const std::string& bdf, const char* label) {  // hwmon tempN_input whose label matches (mem/junction)
    const std::string base = "/sys/bus/pci/devices/" + bdf + "/hwmon/";
    for (int h = 0; h < 32; ++h)
        for (int i = 1; i <= 3; ++i) {
            std::ifstream l(base + "hwmon" + std::to_string(h) + "/temp" + std::to_string(i) + "_label");
            std::string name;
            if (!(l >> name) || name != label) continue;
            std::ifstream v(base + "hwmon" + std::to_string(h) + "/temp" + std::to_string(i) + "_input");
            double milli = 0;
            if (v >> milli) return milli / 1000.0;
        }
    return -1;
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
    // Heat soak: all cards stream local copies concurrently until the pre-warm time is up.
    const char* pw = std::getenv("VJ_BENCH_PREWARM_S");
    const double prewarm_s = std::clamp(pw ? std::atof(pw) : 30.0, 0.0, 120.0);
    for (const auto t0 = Clock::now(); seconds_since(t0) < prewarm_s;) {
        for (size_t g = 0; g < n; ++g)
            enqueue_copies(dev, g, *dev.get_kernel(g, "kfd_memcpy_u32"), CopyArgs{local[g], src[g], kU32}, 50);
        for (size_t g = 0; g < n; ++g) check(dev.wait_idle(g), "pre-warm batch failed");
    }
    std::printf("{\"bench\":\"p2p_bw\",\"warm\":true,\"prewarm_s\":%.0f,\"bytes\":%llu,\"repeats\":%d,\"trials\":%d,"
                "\"stat\":\"median\",\"gpus\":[", prewarm_s, (unsigned long long)kBytes, kRepeats, kTrials);
    for (size_t g = 0; g < n; ++g) {
        const auto* k = dev.get_kernel(g, "kfd_memcpy_u32");
        check(k, "kfd_memcpy_u32 missing");
        const double bw = copy_gbs(dev, g, *k, local[g], src[g]);  // read + write: 2x bytes cross HBM
        const auto& bdf = dev.devices()[g].bdf;
        std::printf("%s{\"gpu\":%zu,\"bdf\":\"%s\",\"unique_id\":\"%s\",\"local_copy_gbs\":%.1f,\"tmem_c\":%.0f,"
                    "\"tjunction_c\":%.0f}", g ? "," : "", g, bdf.c_str(), dev.devices()[g].unique_id_hex.c_str(), bw,
                    temp_c(bdf, "mem"), temp_c(bdf, "junction"));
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
