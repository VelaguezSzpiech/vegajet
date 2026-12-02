// SPDX-License-Identifier: AGPL-3.0-only
// VJ-400 GPU upload check: N MiB of a known pattern through the VJ-400 H2D upload adapter
// (core/upload_device_sdma.hpp, an upload::UploadDevice over kfd::Device::sdma_upload), back down
// through the device, and a byte-exact comparison. Everything device-side goes through VegaJet's own
// KFD runtime: no HIP/ROCm runtime is linked (cmake/lanes/vj400.cmake refuses a binary that needs one).
//
// Honest scope of the check:
//   H2D  host pattern -> device VA            engine sdma      (kfd::Device::sdma_upload)
//   D2H  device VA -> host                    engine sdma      (kfd::Device::sdma_copy, --mode sdma)
//                                            engine compute   (kfd_memcpy_u32 + pinned arena, --mode compute)
// The host buffer is poisoned before the download, so a "correct" result proves the bytes came back from the
// device and not from the buffer that was uploaded. A leg the adapter cannot run is a FAIL with its reason
// (exit 1); a host without a KFD device or with VEGAJET_CPU_ONLY=ON is a SKIP (exit 77), never a pass.
//
// Output: one JSON object on stdout with bytes, per-leg GB/s, the engines actually used and `"result": "PASS"`;
// failures print `VJ400 upload FAIL: <reason>` on stderr. Usage: vj400_upload_bench [--mib N] [--mode sdma|compute]
#include "core/gpu_select.hpp"
#include "core/kfd_device.hpp"
#include "core/upload_device_sdma.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <unistd.h>

namespace {
namespace kfd = vegajet::kfd;
namespace up = vegajet::upload;
namespace tr = vegajet::transport;
namespace gpusel = vegajet::gpusel;

constexpr int kSkip = 77;
constexpr const char* kUsage = "usage: %s [--mib N] [--mode sdma|compute]\n";
constexpr uint64_t kPage = 4096;
// The runtime's restore-only VRAM workspace: enough to hold the check's buffer, no weight arena.
constexpr double kVramArenaGib = 0.5;
constexpr size_t kHostPinnedMb = 64;

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The known pattern: position-dependent, so a shifted or partially copied range cannot match. Each 4-byte word is
// a function of its index, with bit 31 always clear so the 0xA5 poison words can never match.
uint32_t pattern_word(uint64_t i) {
    // Unsigned 32-bit wraparound is intended (a cheap bit mixer); it is well defined, not overflow.
    const uint32_t mixed = static_cast<uint32_t>(static_cast<uint64_t>(static_cast<uint32_t>(i)) * 2654435761u) ^
                           static_cast<uint32_t>(i >> 13);
    return mixed & 0x7fffffffu;
}

std::string json_escape(const std::string& in) {
    std::string out;
    for (char c : in) {
        if (c == '"' || c == '\\') out += '\\';
        if (c == '\n') {
            out += "\\n";
            continue;
        }
        out += c;
    }
    return out;
}

bool parse_args(int argc, char** argv, uint64_t& mib, up::CopyMode& mode) {
    const char* env_mib = std::getenv("VJ400_UPLOAD_MIB");
    if (env_mib && *env_mib) mib = std::strtoull(env_mib, nullptr, 10);
    const char* env_mode = std::getenv("VJ400_DOWNLOAD_MODE");
    std::string mode_name = env_mode && *env_mode ? env_mode : "sdma";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mib" && i + 1 < argc) {
            mib = std::strtoull(argv[++i], nullptr, 10);
        } else if (a == "--mode" && i + 1 < argc) {
            mode_name = argv[++i];
        } else {
            return false;
        }
    }
    if (mode_name == "sdma") mode = up::CopyMode::Sdma;
    else if (mode_name == "compute") mode = up::CopyMode::Compute;
    else return false;
    return mib > 0 && mib <= 2048;
}
} // namespace

int main(int argc, char** argv) {
    uint64_t mib = 64;
    up::CopyMode mode = up::CopyMode::Sdma;
    if (argc > 1 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        std::printf(kUsage, argv[0]);
        return 0;
    }
    if (!parse_args(argc, argv, mib, mode)) {
        std::fprintf(stderr, kUsage, argv[0]);
        return 2;
    }
    const char* mode_name = mode == up::CopyMode::Sdma ? "sdma" : "compute";
    try {
        // Two independent checks, because the runtime's stubs also "succeed": this binary must have the device
        // runtime compiled in, and the host must expose /dev/kfd. Otherwise there is nothing to run (SKIP, seq 77).
        if (!kfd::Device::compiled_with_gpu() || ::access("/dev/kfd", R_OK | W_OK) != 0) {
            std::fprintf(stderr, "VJ400 upload SKIP: no KFD device (CPU build or no accessible /dev/kfd)\n");
            return kSkip;
        }
        const std::string spec = std::getenv("VJ_GPU_DEVICES") ? std::getenv("VJ_GPU_DEVICES") : "all";
        gpusel::Selection sel;
        std::string why;
        if (!gpusel::parse(spec, sel, &why)) {
            std::fprintf(stderr, "VJ400 upload FAIL: VJ_GPU_DEVICES=%s: %s\n", spec.c_str(), why.c_str());
            return 1;
        }
        // One card, on purpose: the adapter is per-device and the rig step leases one card.
        if (!sel.all && sel.indices.size() != 1) {
            std::fprintf(stderr, "VJ400 upload FAIL: VJ_GPU_DEVICES=%s selects %zu cards; the check is single-card\n",
                         spec.c_str(), sel.indices.size());
            return 1;
        }

        const uint64_t bytes = mib * 1024ull * 1024ull;
        kfd::Device rt;
        if (!rt.init(kVramArenaGib, kHostPinnedMb, &why)) {
            std::fprintf(stderr, "VJ400 upload FAIL: KFD init: %s\n", why.c_str());
            return 1;
        }
        if (rt.num_gpus() < 1) {
            std::fprintf(stderr, "VJ400 upload SKIP: no KFD device after VJ_GPU_DEVICES filtering\n");
            return kSkip;
        }
        const auto& dev = rt.devices().front();
        up::SdmaUploadDevice adapter(rt, 0, kfd::resolve_hsaco_dir());
        if (!adapter.open()) {
            std::fprintf(stderr, "VJ400 upload FAIL: adapter: %s\n", adapter.reason().c_str());
            return 1;
        }
        // The SDMA queue must exist before any byte moves: computing the download leg below is optional, but a FAIL
        // with no engine would also do a host memcpy and lose the point of the check.
        if (!adapter.ensure_sdma()) {
            std::fprintf(stderr, "VJ400 upload FAIL: %s\n", adapter.reason().c_str());
            return 1;
        }
        const kfd::Device::SdmaInfo sdma = adapter.sdma_info();

        const uint64_t vram_va = rt.vram_arena(0).alloc(bytes, kPage);
        if (vram_va == 0) {
            std::fprintf(stderr, "VJ400 upload FAIL: VRAM allocation of %llu bytes failed\n",
                         static_cast<unsigned long long>(bytes));
            return 1;
        }
        const tr::DeviceBuffer dst{0, vram_va, bytes, tr::DType::U8, 8, tr::AddressKind::VirtualAddress};

        std::vector<uint32_t> host(bytes / 4), back(bytes / 4, 0xA5A5A5A5u);
        for (uint64_t i = 0; i < host.size(); ++i) host[i] = pattern_word(i);

        // H2D through the adapter. Timed from the adapter call only; the queue already exists.
        const double h2d_t0 = now_s();
        const auto up_err = adapter.upload_range(host.data(), bytes, dst, 0);
        const double h2d_s = now_s() - h2d_t0;
        if (up_err) {
            std::fprintf(stderr, "VJ400 upload FAIL: H2D: %s\n", up_err.message.c_str());
            return 1;
        }
        // Poison the host copy: anything that matches afterwards came back from the device.
        std::fill(host.begin(), host.end(), 0xA5A5A5A5u);

        const double d2h_t0 = now_s();
        const auto down_err = adapter.download_range(dst.address, 0, back.data(), bytes, mode);
        const double d2h_s = now_s() - d2h_t0;
        if (down_err) {
            std::fprintf(stderr, "VJ400 upload FAIL: D2H (%s): %s\n", mode_name, down_err.message.c_str());
            return 1;
        }

        // Byte-exact check; the first difference is reported with both words so a stale/poisoned page is obvious.
        uint64_t mismatches = 0, first = ~uint64_t(0);
        for (uint64_t i = 0; i < back.size(); ++i) {
            const uint32_t want = pattern_word(i);
            if (back[i] != want) {
                if (!mismatches) first = i;
                ++mismatches;
            }
        }
        const auto sdma_after = adapter.sdma_info();
        const double h2d_gbs = h2d_s > 0 ? double(bytes) / h2d_s / 1e9 : 0.0;
        const double d2h_gbs = d2h_s > 0 ? double(bytes) / d2h_s / 1e9 : 0.0;
        const bool ok = mismatches == 0 && adapter.upload_sdma_legs() == adapter.uploads();
        std::printf(
            "{\"step\": \"VJ-400-upload-h2d\", \"result\": \"%s\", \"bytes\": %llu, \"mib\": %llu, "
            "\"device_index\": %d, \"bdf\": \"%s\", \"unique_id\": \"%s\", "
            "\"h2d_engine\": \"sdma\", \"h2d_gb_s\": %.3f, \"h2d_seconds\": %.6f, "
            "\"d2h_engine\": \"%s\", \"d2h_gb_s\": %.3f, \"d2h_seconds\": %.6f, "
            "\"mismatch_words\": %llu, \"first_mismatch_word\": %lld, "
            "\"sdma_ring_bytes\": %u, \"sdma_max_packet\": %u, \"sdma_copies\": %llu, \"sdma_copy_bytes\": %llu, "
            "\"adapter_uploads\": %llu, \"adapter_downloads\": %llu}\n",
            ok ? "PASS" : "FAIL", static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(mib),
            adapter.info().device_index, json_escape(dev.bdf).c_str(), json_escape(dev.unique_id_hex).c_str(),
            h2d_gbs, h2d_s, mode_name, d2h_gbs, d2h_s, static_cast<unsigned long long>(mismatches),
            static_cast<long long>(mismatches ? static_cast<int64_t>(first) : -1), sdma.ring_bytes, sdma.max_packet,
            static_cast<unsigned long long>(sdma_after.copies),
            static_cast<unsigned long long>(sdma_after.copy_bytes),
            static_cast<unsigned long long>(adapter.uploads()),
            static_cast<unsigned long long>(adapter.downloads()));
        if (!ok) {
            if (mismatches) {
                const uint32_t got = back[first], want = pattern_word(first);
                std::fprintf(stderr,
                             "VJ400 upload FAIL: %llu of %zu words differ; first at word %llu: got 0x%08x want "
                             "0x%08x\n",
                             static_cast<unsigned long long>(mismatches), back.size(),
                             static_cast<unsigned long long>(first), got, want);
            } else {
                std::fprintf(stderr, "VJ400 upload FAIL: not every upload leg ran on SDMA\n");
            }
            return 1;
        }
        rt.shutdown();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "VJ400 upload FAIL: %s\n", e.what());
        return 1;
    }
}
