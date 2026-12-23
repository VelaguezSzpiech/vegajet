// SPDX-License-Identifier: AGPL-3.0-only
// Card-0 diagnostic benchmark for KFD packet-ring / kernarg placement (coordinator-run under the rig queue only).
//
// For each of five placements, a fresh child process opens card 0 through the raw KFD runtime, loads the real
// DS4.1 router-logits kernel (vj_ds41_router_logits), and runs 100 changing-argument steps x 2 dispatches
// (= 200 real DS4.1 dispatches). Every step rewrites the kernarg slot (different input buffer, output slot and
// status pointer) and waits for the token-end BARRIER_AND before the next step, so stale L2 kernarg lines or a
// partially flushed VRAM ring show up as a byte mismatch. Outputs of every step are compared byte-for-byte
// against the GTT-ring/GTT-kernarg arm, and the reference arm must repeat byte-identically every 4 steps.
//
//   vj_bench_vram_aql_ring [HSACO_DIR]
//
// Placement arms:
//   0  GTT ring    + GTT kernargs
//   1  GTT ring    + UC VRAM kernargs  (VJ_VRAM_KERNARG=1)
//   2  GTT ring    + NC VRAM kernargs  (VJ_VRAM_KERNARG=2)
//   3  VRAM AQL    + UC VRAM kernargs  (VJ_VRAM_AQL_RING=1, VJ_VRAM_KERNARG=1)
//   4  VRAM AQL    + NC VRAM kernargs  (VJ_VRAM_AQL_RING=1, VJ_VRAM_KERNARG=2)
#include "core/kfd_runtime.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {
using vegajet::kfd::Device;
using vegajet::kfd::KfdArena;
using vegajet::kfd::LoadedKernel;
using vegajet::kfd::Runtime;

constexpr uint64_t kArmMagic = 0x564a565241514c31ULL;  // "VJVRAQL1"
constexpr uint32_t kRows = 136;                        // DS4.1 recipe-D router expert count
constexpr uint32_t kDim = 5120;
constexpr uint32_t kSteps = 100;
constexpr uint32_t kDispatchesPerStep = 2;
constexpr uint32_t kInputs = 4;
constexpr uint32_t kThreads = 256;
static_assert(kSteps * kDispatchesPerStep == 200, "benchmark runs 200 real DS4.1 dispatches");

struct Arm {
    const char* label;
    const char* ring_env;
    const char* kernarg_env;
};
constexpr Arm kArms[5] = {
    {"GTT ring + GTT kernargs", "0", "0"},
    {"GTT ring + UC VRAM kernargs", "0", "1"},
    {"GTT ring + NC VRAM kernargs", "0", "2"},
    {"VRAM AQL ring + UC VRAM kernargs", "1", "1"},
    {"VRAM AQL ring + NC VRAM kernargs", "1", "2"},
};

struct ArmHeader {
    uint64_t magic = kArmMagic;
    uint64_t status = 0;       // 0 = ok, 1 = failure
    uint64_t payload_bytes = 0;  // kSteps * kDispatchesPerStep * kRows * 4 when ok
    uint64_t total_ns = 0;       // timed 100-step loop
    uint64_t dispatches = 0;
    uint64_t steps = 0;
    uint64_t rows = kRows;
};

void write_all(int fd, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    while (n) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return;
        }
        p += static_cast<size_t>(w);
        n -= static_cast<size_t>(w);
    }
}

bool read_all(int fd, void* data, size_t n) {
    auto* p = static_cast<uint8_t*>(data);
    while (n) {
        const ssize_t r = ::read(fd, p, n);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        p += static_cast<size_t>(r);
        n -= static_cast<size_t>(r);
    }
    return true;
}

std::vector<float> make_input(uint32_t slot) {
    std::vector<float> v(kDim);
    for (uint32_t i = 0; i < kDim; ++i) {
        const uint32_t x = (i * (37u + 2u * slot) + 11u * (slot + 1u)) % 251u;
        v[i] = (static_cast<float>(x) - 125.0f) * (0.0078125f * (slot + 1u));
    }
    return v;
}

void run_arm_child(const std::string& hsaco_dir, const Arm& arm, int out_fd) {
    ArmHeader hdr{};
    try {
        setenv("VJ_GPU_DEVICES", "0", 0);
        setenv("VJ_VRAM_AQL_RING", arm.ring_env, 1);
        setenv("VJ_VRAM_KERNARG", arm.kernarg_env, 1);
        unsetenv("VJ_VRAM_KERNARG_FLUSH");

        Runtime rt;
        std::string err;
        if (!rt.init(0.25, 16, &err))
            throw std::runtime_error("init card 0: " + err);
        if (rt.num_gpus() != 1)
            throw std::runtime_error("expected one selected card 0, got " + std::to_string(rt.num_gpus()));
        const std::string base_object = hsaco_dir + "/vj_kfd_base.hsaco";
        if (!rt.load_hsaco(0, base_object, &err))
            throw std::runtime_error("load " + base_object + ": " + err);
        const std::string object = hsaco_dir + "/vj_ds41_router_gemv.hsaco";
        if (!rt.load_hsaco(0, object, &err))
            throw std::runtime_error("load " + object + ": " + err);
        const LoadedKernel* kernel = rt.get_kernel(0, "vj_ds41_router_logits");
        if (!kernel)
            throw std::runtime_error("vj_ds41_router_logits missing from " + object);

        KfdArena& arena = rt.vram_arena(0);
        const uint64_t w_va = arena.alloc(uint64_t(kRows) * kDim * sizeof(float), 256);
        std::vector<uint64_t> x_va(kInputs), scratch_va(2);
        for (auto& v : x_va) v = arena.alloc(uint64_t(kDim) * sizeof(float), 256);
        const uint64_t out_bytes = uint64_t(kSteps) * kDispatchesPerStep * kRows * sizeof(float);
        const uint64_t out_va = arena.alloc(out_bytes, 256);
        const uint64_t status_va = arena.alloc(uint64_t(kSteps) * kDispatchesPerStep * sizeof(uint32_t), 256);
        for (auto& v : scratch_va) v = arena.alloc(uint64_t(kRows) * sizeof(float), 256);
        if (!w_va || !out_va || !status_va || !x_va[0] || !x_va[3] || !scratch_va[1])
            throw std::runtime_error("VRAM arena allocation failed");

        std::vector<float> weights(uint64_t(kRows) * kDim);
        for (uint64_t i = 0; i < weights.size(); ++i) {
            const int q = static_cast<int>((i * 53u + 17u) % 193u) - 96;
            weights[i] = static_cast<float>(q) * 0.015625f;
        }
        if (!rt.upload_to_vram(0, w_va, weights.data(), weights.size() * sizeof(float)))
            throw std::runtime_error("weight upload failed");
        for (uint32_t s = 0; s < kInputs; ++s) {
            const auto x = make_input(s);
            if (!rt.upload_to_vram(0, x_va[s], x.data(), x.size() * sizeof(float)))
                throw std::runtime_error("input upload failed");
        }
        const std::vector<uint8_t> sentinel(out_bytes, 0xff);
        if (!rt.upload_to_vram(0, out_va, sentinel.data(), sentinel.size()))
            throw std::runtime_error("output sentinel upload failed");
        const std::vector<uint32_t> zeros(kSteps * kDispatchesPerStep, 0);
        if (!rt.upload_to_vram(0, status_va, zeros.data(), zeros.size() * sizeof(uint32_t)))
            throw std::runtime_error("status upload failed");

        auto launch = [&](uint32_t step, uint32_t disp, uint64_t y_va, uint64_t st_va) {
            vjds41spec::RouterLogitsArgs a{};
            a.x = x_va[(step + disp) % kInputs];
            a.w = w_va;
            a.y = y_va;
            a.status = st_va;
            a.dim = kDim;
            a.rows = kRows;
            a.w_fmt = 0;   // fp32 router image
            a.flags = 1;   // exact gemv_f32 fast order
            if (!rt.enqueue_kernel(0, *kernel, kRows * kThreads, 1, 1, kThreads, 1, 1, &a, sizeof(a), true))
                throw std::runtime_error("enqueue_kernel failed");
        };

        // Warm the kernel and queue paths without touching the measured output slots.
        for (uint32_t d = 0; d < 2; ++d)
            launch(0, d, scratch_va[d], status_va);
        if (!rt.submit_batch(0) || !rt.wait_idle(0))
            throw std::runtime_error("warmup submit/wait failed");

        const uint64_t row_bytes = uint64_t(kRows) * sizeof(float);
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t step = 0; step < kSteps; ++step) {
            for (uint32_t d = 0; d < kDispatchesPerStep; ++d) {
                const uint64_t slot = uint64_t(step) * kDispatchesPerStep + d;
                launch(step, d, out_va + slot * row_bytes, status_va + slot * sizeof(uint32_t));
            }
            if (!rt.submit_batch(0) || !rt.wait_idle(0))
                throw std::runtime_error("step submit/wait failed at step " + std::to_string(step));
        }
        const auto t1 = std::chrono::steady_clock::now();
        hdr.total_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        hdr.dispatches = uint64_t(kSteps) * kDispatchesPerStep;
        hdr.steps = kSteps;
        hdr.rows = kRows;

        std::vector<uint8_t> payload(out_bytes);
        if (!rt.download_from_vram(0, payload.data(), out_va, payload.size()))
            throw std::runtime_error("output download failed");
        std::vector<uint32_t> statuses(kSteps * kDispatchesPerStep);
        if (!rt.download_from_vram(0, statuses.data(), status_va, statuses.size() * sizeof(uint32_t)))
            throw std::runtime_error("status download failed");
        for (uint32_t s : statuses)
            if (s != 0) throw std::runtime_error("kernel reported nonzero status");
        for (size_t i = 0; i < payload.size(); i += sizeof(uint32_t)) {
            uint32_t bits;
            std::memcpy(&bits, payload.data() + i, sizeof bits);
            float v;
            std::memcpy(&v, &bits, sizeof v);
            if (!std::isfinite(v)) throw std::runtime_error("non-finite output (untouched slot or stale kernarg)");
        }
        hdr.payload_bytes = payload.size();
        write_all(out_fd, &hdr, sizeof hdr);
        write_all(out_fd, payload.data(), payload.size());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[vj_bench_vram_aql_ring] arm %s failed: %s\n", arm.label, e.what());
        hdr.status = 1;
        hdr.payload_bytes = 0;
        write_all(out_fd, &hdr, sizeof hdr);
    }
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc > 2) {
        std::fprintf(stderr, "usage: vj_bench_vram_aql_ring [HSACO_DIR]\n");
        return 2;
    }
    if (!Device::compiled_with_gpu()) {
        std::fprintf(stderr, "vj_bench_vram_aql_ring SKIP: CPU-only build (no KFD runtime)\n");
        return 77;
    }
    const std::string hsaco_dir = argc == 2 ? argv[1] : vegajet::kfd::resolve_hsaco_dir();
    if (!std::getenv("VJ_GPU_DEVICES")) setenv("VJ_GPU_DEVICES", "0", 0);

    std::vector<uint8_t> reference;
    uint64_t reference_ns = 0;
    bool failed = false;
    for (size_t arm_idx = 0; arm_idx < sizeof(kArms) / sizeof(kArms[0]); ++arm_idx) {
        int pipefd[2];
        if (pipe(pipefd) != 0) throw std::runtime_error("pipe failed");
        std::fflush(nullptr);
        const pid_t pid = fork();
        if (pid < 0) throw std::runtime_error("fork failed");
        if (pid == 0) {
            close(pipefd[0]);
            run_arm_child(hsaco_dir, kArms[arm_idx], pipefd[1]);
            close(pipefd[1]);
            _exit(0);
        }
        close(pipefd[1]);
        ArmHeader hdr{};
        const bool have_hdr = read_all(pipefd[0], &hdr, sizeof hdr) && hdr.magic == kArmMagic && hdr.status == 0;
        std::vector<uint8_t> payload;
        if (have_hdr && hdr.payload_bytes) {
            payload.resize(static_cast<size_t>(hdr.payload_bytes));
            if (!read_all(pipefd[0], payload.data(), payload.size())) {
                hdr.status = 1;
            }
        }
        close(pipefd[0]);
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) failed = true;
        if (!have_hdr || hdr.status != 0 || payload.size() != uint64_t(kSteps) * kDispatchesPerStep * kRows * 4) {
            std::fprintf(stderr, "[vj_bench_vram_aql_ring] arm %zu (%s) failed\n", arm_idx, kArms[arm_idx].label);
            failed = true;
            continue;
        }
        if (arm_idx == 0) {
            reference = payload;
            reference_ns = hdr.total_ns;
            // Reference invariants: the changed arguments take effect (step 0 != step 1) and repeat every 4 steps.
            const size_t row_bytes = size_t(kRows) * sizeof(float);
            const size_t step_bytes = row_bytes * kDispatchesPerStep;
            bool changed = false;
            for (size_t off = 0; off < step_bytes; off += 4) {
                uint32_t a, b;
                std::memcpy(&a, reference.data() + off, 4);
                std::memcpy(&b, reference.data() + step_bytes + off, 4);
                if (a != b) { changed = true; break; }
            }
            if (!changed) {
                std::fprintf(stderr, "[vj_bench_vram_aql_ring] reference arm did not change across steps\n");
                failed = true;
            }
            for (uint32_t s = 0; s + 4 < kSteps && !failed; ++s) {
                if (std::memcmp(reference.data() + size_t(s) * step_bytes,
                                reference.data() + size_t(s + 4) * step_bytes, step_bytes) != 0) {
                    std::fprintf(stderr, "[vj_bench_vram_aql_ring] reference step %u != step %u (input cycle broken)\n",
                                 s, s + 4);
                    failed = true;
                }
            }
        } else if (payload != reference) {
            const size_t step_bytes = size_t(kRows) * sizeof(float) * kDispatchesPerStep;
            size_t bad_step = 0;
            for (uint32_t s = 0; s < kSteps; ++s)
                if (std::memcmp(payload.data() + size_t(s) * step_bytes, reference.data() + size_t(s) * step_bytes,
                                step_bytes) != 0) {
                    bad_step = s;
                    break;
                }
            std::fprintf(stderr, "[vj_bench_vram_aql_ring] arm %zu (%s): byte parity FAILED at step %zu\n",
                         arm_idx, kArms[arm_idx].label, bad_step);
            failed = true;
        }
        const double us_per_dispatch = double(hdr.total_ns) / 1000.0 / double(hdr.dispatches);
        std::printf("arm %zu %-33s  %.3f ms / %llu dispatches  %.2f us/dispatch  step-parity %s\n", arm_idx,
                    kArms[arm_idx].label, double(hdr.total_ns) / 1e6, static_cast<unsigned long long>(hdr.dispatches),
                    us_per_dispatch, arm_idx == 0 ? "reference" : "byte-exact ALL 100 steps");
    }
    if (failed) {
        std::fprintf(stderr, "vj_bench_vram_aql_ring: FAIL\n");
        return 1;
    }
    std::printf("vj_bench_vram_aql_ring: PASS (200 real DS4.1 dispatches x 5 placements; 100 changing-argument steps "
                "byte-exact on every arm; arm 0 %.3f ms)\n", double(reference_ns) / 1e6);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "vj_bench_vram_aql_ring: %s\n", e.what());
    return 1;
}
