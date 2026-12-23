// SPDX-License-Identifier: AGPL-3.0-only
// Live diagnostic: coordinator only, on one leased card. Never registered with CTest.
#include "core/ds41_tag_mri.hpp"
#include "core/kfd_aql.hpp"
#include "core/kfd_runtime.hpp"
#include "tools/vj_bench_raw_common.hpp"
#include "tools/vj_kfd_gap_workload.hpp"
#include <algorithm>
#include <cerrno>
#include <memory>
#include <strings.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
using namespace vj_kfd_gap;
using namespace vjrawbench;
using namespace vegajet::kfd;
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;

struct ParityError : std::runtime_error { using std::runtime_error::runtime_error; };
void require(bool ok, const std::string& msg) { if (!ok) throw std::runtime_error(msg); }
void env(const char* key, bool on) { require(setenv(key, on ? "1" : "0", 1) == 0, key); }

struct Result { double wall_ms, event_ms, stage_ms = 0; };
// About 2 s across all timing windows, excluding loads, parity, and warm-ups.
template <class Run> Result measure(Run run, unsigned packets, const char* mode) {
    std::vector<double> wall, events, stage;
    const auto start = Clock::now();
    do {
        const Result r = run();
        wall.push_back(r.wall_ms);
        if (r.event_ms > 0) events.push_back(r.event_ms);
        if (r.stage_ms > 0) stage.push_back(r.stage_ms);
    } while (Ms(Clock::now() - start).count() < 210 && wall.size() < 1024);
    const auto med = [](std::vector<double>& s) {
        std::sort(s.begin(), s.end());
        return s[s.size() / 2];
    };
    const double ms = med(wall), ev = events.empty() ? 0 : med(events);
    std::printf("%-24s n=%3zu batch=%8.4f ms wall  %8.3f us/real  %8.3f us/dispatch (%u dispatches)",
                mode, wall.size(), ms, ms * 1000 / real_launches, ms * 1000 / packets, packets);
    if (ev) std::printf("  HIP event=%8.4f ms (%8.3f us/real)", ev, ev * 1000 / real_launches);
    if (!stage.empty()) std::printf("  host stage=%.4f ms", med(stage));
    std::putchar('\n');
    std::fflush(stdout);
    return {ms, ev};
}

std::unique_ptr<OutputImage> run_hip(const std::string& dir, char* bdf, int bdf_size) {
    check(hipDeviceGetPCIBusId(bdf, bdf_size, 0));
    const auto devices = Device::scan_gfx906_topology();
    require(!devices.empty() && strcasecmp(bdf, devices.front().bdf.c_str()) == 0,
            "HIP device 0 and KFD device 0 are not the same card; check lease/visibility");
    check(hipSetDevice(0));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    require(std::strncmp(prop.gcnArchName, "gfx906", 6) == 0, "HIP device 0 is not gfx906");
    Buffer input(compact_stride * vj_kfd_gap::layers), output(sizeof(OutputImage));
    std::array<std::unique_ptr<vjrawbench::Kernel>, Stamp> k;
    for (size_t j = 0; j < k.size(); ++j)
        k[j] = std::make_unique<vjrawbench::Kernel>(dir, kernels[j].object, kernels[j].symbol);
    auto in = std::make_unique<Inputs>();
    for (unsigned l = 0; l < vj_kfd_gap::layers; ++l) {
        fill_input(*in, l);
        check(hipMemcpy(reinterpret_cast<void*>(input + l * compact_stride), in.get(), sizeof(Inputs), hipMemcpyHostToDevice));
    }
    auto batch = make_batch(input, compact_stride, output);
    const Event start, stop;
    const auto run = [&] {
        const auto host = Clock::now();
        check(hipEventRecord(start.e, nullptr));
        for (auto& l : batch) {
            size_t bytes = l.bytes;
            void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, l.args.data(), HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
            check(hipModuleLaunchKernel(k[l.op]->fn, l.groups, 1, 1, kernels[l.op].wg, 1, 1, 0, nullptr, nullptr, extra));
        }
        check(hipEventRecord(stop.e, nullptr));
        check(hipEventSynchronize(stop.e));
        const double wall = Ms(Clock::now() - host).count();
        float ms = 0;
        check(hipEventElapsedTime(&ms, start.e, stop.e));
        return Result{wall, ms};
    };
    const auto parity_run = [&](OutputImage& img, uint8_t poison) {
        poison_output(img, poison);
        check(hipMemcpy(output.ptr, &img, sizeof img, hipMemcpyHostToDevice));
        run();
        check(hipMemcpy(&img, output.ptr, sizeof img, hipMemcpyDeviceToHost));
        require(output_status_ok(img), "HIP output status/k_eff failed");
    };
    auto ref = std::make_unique<OutputImage>(), other = std::make_unique<OutputImage>();
    parity_run(*ref, 0x55);
    parity_run(*other, 0xaa);
    require(exact(*ref, *other), "HIP reference changed with output poison (unwritten or unstable bytes)");
    measure(run, real_launches, "HIP");
    std::puts("  HIP reference: exact across two output poisons");
    return ref;
}

struct KfdRun {
    Runtime rt;
    std::array<const LoadedKernel*, Count> k{};
    std::string why;
    uint64_t compact = 0, spread = 0, out = 0, stamps = 0, scrub = 0;
    const OutputImage& ref;
    bool available = false;

    KfdRun(const std::string& dir, const char* bdf, const OutputImage& expected, bool vram) : ref(expected) {
        env("VJ_VRAM_KERNARG", vram);
        const bool ok = rt.prepare_compute(vram ? 0.5 : 3.0, 16, &why);
        require(ok, "KFD prepare: " + why);
        require(rt.num_gpus() == 1 && strcasecmp(bdf, rt.devices()[0].bdf.c_str()) == 0,
                "HIP device 0 and KFD device 0 are not the same card; check lease/visibility");
        for (unsigned j = 0; j < Scrub; ++j) {
            const bool loaded = rt.load_hsaco(0, dir + '/' + kernels[j].object, &why);
            require(loaded, "KFD load: " + why);
        }
        const bool activated = rt.activate_compute_ranks(1, &why);
        require(activated, "KFD activate: " + why);
        if (vram && !rt.uses_vram_kernargs(0)) {
            std::puts("KFD VRAM skipped: CPU-visible UC VRAM/HDP path unavailable; not timing GTT fallback");
            return;
        }
        require(rt.uses_vram_kernargs(0) == vram, "unexpected KFD kernarg placement");
        for (size_t j = 0; j < k.size(); ++j) {
            k[j] = rt.get_kernel(0, kernels[j].symbol);
            require(k[j] && !k[j]->private_segment_fixed_size, std::string("missing or spilling kernel: ") + kernels[j].symbol);
        }
        auto& arena = rt.vram_arena(0);
        compact = arena.alloc(compact_stride * vj_kfd_gap::layers, 256);
        out = arena.alloc(sizeof(OutputImage), 256);
        stamps = arena.alloc(stamp_count * sizeof(uint64_t), 256);
        if (!vram) {
            spread = arena.alloc(spread_bytes, 2 * mib);
            scrub = arena.alloc(2 * scrub_bytes, 2 * mib);
        }
        require(compact && out && stamps && (vram || (spread && scrub)), "KFD arena alloc failed");
        if (scrub) {
            const std::vector<uint8_t> data(4 * mib, 0x37);
            for (size_t off = 0; off < scrub_bytes; off += data.size())
                upload(scrub + off, data.data(), data.size());
        }
        auto in = std::make_unique<Inputs>();
        for (unsigned l = 0; l < vj_kfd_gap::layers; ++l) {
            fill_input(*in, l);
            upload(compact + l * compact_stride, in.get(), sizeof(Inputs));
            if (spread) upload(spread + l * spread_stride, in.get(), sizeof(Inputs));
        }
        available = true;
    }

    void upload(uint64_t va, const void* p, size_t n) {
        require(rt.upload_to_vram(0, va, p, n), "KFD upload failed");
    }

    Result arm(const char* mode, bool acq_none, bool rel_none, bool tagged = false, bool spaced = false,
               bool scrubbed = false) {
        env("VJ_AQL_ACQ_NONE", acq_none);
        env("VJ_AQL_RELEASE_NONE", rel_none);
        auto batch = make_batch(spaced ? spread : compact, spaced ? spread_stride : compact_stride,
                                out, tagged ? stamps : 0);
        if (scrubbed) prepend_scrub_and_bracket(batch, scrub, stamps);
        std::vector<AqlPrebakedDispatch> spec;
        spec.reserve(batch.size());
        for (const auto& l : batch) {
            AqlPrebakedDispatch d{};
            d.kernel = k[l.op];
            d.block_x = kernels[l.op].wg;
            d.grid_x = l.groups * d.block_x;
            d.kernargs = l.args.data();
            d.kernarg_bytes = static_cast<uint32_t>(l.bytes);
            d.barrier = d.rank_local = true;
            spec.push_back(d);
        }
        AqlFenceScopeCounts c;
        prebaked_dispatch_headers(spec.data(), spec.size(), false, false, &c);
        rt.invalidate_prebaked(0);
        const auto run = [&] {
            const auto start = Clock::now();
            const auto status = rt.submit_prebaked(0, spec, &why, /*publish_now=*/false);
            if (status != PrebakedStatus::Submitted) throw std::runtime_error(std::string(mode) + " submit: " + why);
            const double stage_ms = Ms(Clock::now() - start).count();
            require(rt.publish_prebaked(0) && rt.wait_idle(0, 1000000), "KFD publish/wait failed");
            return Result{Ms(Clock::now() - start).count(), 0, stage_ms};
        };
        std::array<uint64_t, stamp_count> ticks{};
        auto got = std::make_unique<OutputImage>();
        poison_output(*got, 0xcc);
        upload(out, got.get(), sizeof(OutputImage));
        if (tagged || scrubbed) upload(stamps, ticks.data(), sizeof ticks);
        const auto compare = [&] {
            require(rt.download_from_vram(0, got.get(), out, sizeof(OutputImage)), "KFD download failed");
            if (!output_status_ok(*got) || !exact(ref, *got)) throw ParityError(std::string(mode) + ": byte parity FAILED");
        };
        run();
        compare(); // reads may evict prebaked slots; warm up again before starting the timer
        run();
        const auto result = measure(run, static_cast<unsigned>(batch.size()), mode);
        if (tagged) {
            require(rt.download_from_vram(0, ticks.data(), stamps, sizeof ticks), "stamp readback failed");
            std::array<uint64_t, 3> sums{};
            require(ticks[0] != 0, "missing initial stamp");
            for (size_t i = 0; i < real_launches; ++i) {
                require(ticks[i + 1] > ticks[i], "missing or unordered MRI stamps");
                const size_t op = i % 5;
                sums[op < 2 ? 0 : op < 4 ? 1 : 2] += ticks[i + 1] - ticks[i];
            }
            using vegajet::ds41tagmri::ticks_to_ms;
            std::printf("  last sample stamp span %.4f ms (router %.4f, dual+rms %.4f, CSA %.4f), not kernel-only\n",
                        ticks_to_ms(ticks.back() - ticks.front()), ticks_to_ms(sums[0]), ticks_to_ms(sums[1]), ticks_to_ms(sums[2]));
        } else if (scrubbed) {
            require(rt.download_from_vram(0, ticks.data(), stamps, 2 * sizeof(uint64_t)), "stamp readback failed");
            require(ticks[0] && ticks[1] > ticks[0], "missing or unordered scrub bracket stamps");
            std::printf("  last sample after-scrub bracket %.4f ms (wall above includes scrub)\n",
                        vegajet::ds41tagmri::ticks_to_ms(ticks[1] - ticks[0]));
        }
        compare();
        std::printf("  byte-exact vs HIP; ACQ S/A/N %zu/%zu/%zu REL S/A/N %zu/%zu/%zu + SYSTEM completion\n",
                    c.system_acquire, c.agent_acquire, c.none_acquire, c.system_release, c.agent_release, c.none_release);
        return result;
    }
};

struct Reference { char bdf[32]; OutputImage output; };
constexpr int kParityFailure = 4;
bool transfer(int fd, void* data, size_t size, bool send_data) {
    auto* p = static_cast<uint8_t*>(data);
    while (size) {
        const ssize_t n = send_data ? send(fd, p, size, MSG_NOSIGNAL) : read(fd, p, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        size -= static_cast<size_t>(n);
    }
    return true;
}

// KFD binds ACQUIRE_VM to one DRM file per GPU in a process. Neither a
// hipDeviceReset nor closing a Device is sufficient isolation for another VM.
int child(const char* self, const char* dir, const char* mode, Reference& ref, bool send_ref) {
    int fd[2];
    require(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0, "reference socketpair failed");
    const auto fd_arg = std::to_string(fd[1]);
    const pid_t pid = fork();
    if (pid == 0) {
        close(fd[0]);
        execlp(self, self, "--run-gpu", dir, mode, fd_arg.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    close(fd[1]);
    if (pid < 0) {
        close(fd[0]);
        throw std::runtime_error("benchmark fork failed");
    }
    const bool copied = transfer(fd[0], &ref, sizeof ref, send_ref);
    close(fd[0]);
    int status;
    pid_t waited;
    do { waited = waitpid(pid, &status, 0); } while (waited < 0 && errno == EINTR);
    require(waited == pid && WIFEXITED(status), std::string(mode) + " worker did not exit normally");
    const int rc = WEXITSTATUS(status);
    require(copied || rc != 0, std::string(mode) + " worker did not transfer reference");
    return rc;
}
} // namespace

int main(int argc, char** argv) try {
    if ((argc != 3 && argc != 5) || std::strcmp(argv[1], "--run-gpu")) {
        std::fprintf(stderr, "usage (leased card 0 only): %s --run-gpu HSACO_DIR\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[2];
    for (unsigned j = 0; j < Scrub; ++j) {
        const auto manifest = vegajet::preflight_guards::verify_hsaco_manifest(dir + '/' + kernels[j].object);
        require(manifest.ok, manifest.why);
    }
    auto ref = std::make_unique<Reference>();
    if (argc == 3) {
        if (const int rc = child(argv[0], argv[2], "hip", *ref, false)) return rc;
        const int gtt_rc = child(argv[0], argv[2], "gtt", *ref, true);
        if (gtt_rc && gtt_rc != kParityFailure) return gtt_rc;
        const int vram_rc = child(argv[0], argv[2], "vram", *ref, true);
        return gtt_rc ? gtt_rc : vram_rc;
    }
    const std::string mode = argv[3];
    const int fd = std::stoi(argv[4]);
    require(fd > STDERR_FILENO, "invalid worker reference descriptor");
    if (mode == "hip") {
        const auto hip_output = run_hip(dir, ref->bdf, sizeof ref->bdf);
        std::memcpy(&ref->output, hip_output.get(), sizeof ref->output);
        require(transfer(fd, ref.get(), sizeof *ref, true), "HIP could not send reference");
        return 0;
    }
    require(mode == "gtt" || mode == "vram", "unknown worker mode");
    require(transfer(fd, ref.get(), sizeof *ref, false), "KFD could not read HIP reference");
    close(fd);
    require(std::memchr(ref->bdf, '\0', sizeof ref->bdf), "invalid HIP device ID");
    env("VJ_GPU_DEVICES", false); // physical KFD enumeration index 0, independent of HIP visibility
    env("VEGAJET_QUEUE_USERPTR", false);
    env("VJ_VRAM_KERNARG_FLUSH", false); // do not accept readback-only mode
    env("VJ_AQL_PREBAKED", true);
    env("VJ_AQL_STRICT_AGENT", false); // match W40 raw; first acquire and final release are SYSTEM
    env("VJ_AQL_ACQ_NONE_BAR0", false);
    env("VJ_DS41_DSPARK_FAST_DRAFT", false);
    const auto release_before = Device::release_refusal_count();
    if (mode == "vram") {
        bool available;
        {
            KfdRun vram(dir, ref->bdf, ref->output, true);
            available = vram.available;
            if (available) vram.arm("KFD UC VRAM AGENT/AGENT", false, false);
        }
        require(Device::teardown_verified(release_before), "KFD VRAM teardown unverified");
        return available ? 0 : 3;
    }
    bool parity_failed = false;
    {
        KfdRun k(dir, ref->bdf, ref->output, false);
        const auto control = k.arm("KFD GTT AGENT/AGENT", false, false);
        // Reduced scopes are diagnostics on finite local kernels only, not a production policy.
        const auto probe = [&](const char* name, bool acq, bool rel) {
            try {
                k.arm(name, acq, rel);
            } catch (const ParityError& e) {
                std::fprintf(stderr, "%s\n", e.what());
                parity_failed = true; // wait/readback succeeded; other isolated arms can still run
            }
        };
        probe("KFD GTT AGENT/NONE", false, true);
        probe("KFD GTT NONE/AGENT", true, false);
        probe("KFD GTT NONE/NONE", true, true);
        const auto tagged = k.arm("KFD GTT MRI", false, false, true);
        std::printf("  MRI - unstamped median wall = %+.4f ms (%+.3f us/inserted stamp)\n",
                    tagged.wall_ms - control.wall_ms, (tagged.wall_ms - control.wall_ms) * 1000 / stamp_count);
        k.arm("KFD GTT compact+scrub", false, false, false, false, true);
        k.arm("KFD GTT spaced+scrub", false, false, false, true, true);
        std::printf("  spaced input VA span %.1f MiB (same touched bytes; scrub does not guarantee cold TLB/L2)\n",
                    spread_bytes / double(mib));
    }
    require(Device::teardown_verified(release_before), "KFD GTT teardown unverified");
    return parity_failed ? kParityFailure : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "vj_bench_kfd_vs_hip_gap: %s\n", e.what());
    return 1;
}
