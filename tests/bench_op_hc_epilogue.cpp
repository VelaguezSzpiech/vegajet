// SPDX-License-Identifier: AGPL-3.0-only
#include "tests/bench_op_common.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include <limits>

namespace {
using namespace vegajet;
using namespace vjbench;
struct Launch { uint64_t program; uint32_t ops, cache; uint64_t status; };
struct RmsQ8 { uint64_t in, add, w, norm, q, ds; uint32_t m, d; float eps; };
constexpr uint32_t kWorkgroups = 240;
constexpr float kEps = 1e-5f;

void bench(kfd::Device& dev, const kfd::LoadedKernel& hc_kernel, const kfd::LoadedKernel& rms_kernel,
           uint32_t streams, uint32_t rank, uint32_t d, bool hidden, Summary& summary, double peak) {
    const uint32_t width = streams * d;
    auto& a = dev.vram_arena(0);
    a.reset();
    const auto alloc = [&](size_t n) { return a.alloc(n * sizeof(float)); };
    const auto dim = [&](uint32_t r) { return r * 71 % width; };
    std::vector<float> x(width), w(width, 1.0f), g(d, 1.0f);
    for (uint32_t i = 0; i < width; ++i) {
        const float pattern = float(int((i % d) % 29) - 13);
        x[i] = hidden ? 1e-5f * (1.0f + pattern / 64.0f) : pattern * ((i / d) % 2 ? 32.0f : 0.125f);
    }
    const uint64_t input = alloc(width), gamma = alloc(width), norm = alloc(width), gate = alloc(width), mixed = alloc(d);
    auto upload = [&](uint64_t va, const std::vector<float>& data) { put(dev, 0, va, data); };
    upload(input, x); upload(gamma, w);
    std::vector<vm::VjVmOpDesc> ops;
    auto add = [&](uint32_t code, uint32_t rows, uint32_t cols, uint64_t ptr0, uint64_t ptr1, uint64_t ptr2 = 0) {
        vm::VjVmOpDesc op{};
        op.opcode = code; op.rows = rows; op.cols = cols; op.ptr0 = ptr0; op.ptr1 = ptr1; op.ptr2 = ptr2;
        op.eps = kEps;
        ops.push_back(op);
    };
    add(vm::HcNorm, streams, d, input, gamma, norm);
    uint64_t down = 0, activated = 0;
    if (rank) {
        down = alloc(rank); activated = alloc(rank);
        std::vector<float> wd(size_t(rank) * width), wu(size_t(width) * rank);
        for (uint32_t r = 0; r < rank; ++r) wd[size_t(r) * width + dim(r)] = 0.5f;
        for (uint32_t i = 0; i < width; ++i) wu[size_t(i) * rank + i % rank] = 0.25f;
        const uint64_t wdown = alloc(wd.size()), wup = alloc(wu.size());
        upload(wdown, wd); upload(wup, wu);
        add(vm::GemvF32, rank, width, wdown, norm, down);
        add(vm::HcActScale, 1, rank, down, activated);
        ops.back().aux0 = streams;
        add(vm::GemvF32, width, rank, wup, activated, gate);
    } else upload(gate, std::vector<float>(width, 0));
    add(vm::HcReduce, streams, d, norm, gate, mixed);
    const uint64_t program = a.alloc(ops.size() * sizeof(ops[0])), status = a.alloc(sizeof(uint32_t));
    put(dev, 0, program, ops);
    const RmsQ8 rms{mixed, 0, alloc(d), alloc(d), a.alloc(d), alloc(d / 16), 1, d, kEps};
    upload(rms.w, g);

    const auto read = [&] {
        auto out = get<float>(dev, 0, norm, width);
        auto append = [&](uint64_t addr, uint32_t count) {
            const auto part = get<float>(dev, 0, addr, count);
            out.insert(out.end(), part.begin(), part.end());
        };
        if (rank) { append(down, rank); append(activated, rank); append(gate, width); }
        append(mixed, d); append(rms.norm, d); append(rms.ds, d / 16);
        for (auto v : get<int8_t>(dev, 0, rms.q, d)) out.push_back(float(v));
        out.push_back(float(get<uint32_t>(dev, 0, status, 1)[0]));
        return out;
    };
    const auto poison = [&] {
        const auto nan = std::numeric_limits<float>::quiet_NaN();
        upload(norm, std::vector<float>(width, nan));
        if (rank) {
            upload(down, std::vector<float>(rank, nan)); upload(activated, std::vector<float>(rank, nan));
            upload(gate, std::vector<float>(width, nan));
        }
        upload(mixed, std::vector<float>(d, nan)); upload(rms.norm, std::vector<float>(d, nan));
        upload(rms.ds, std::vector<float>(d / 16, nan));
        put(dev, 0, rms.q, std::vector<int8_t>(d, -128));
        put(dev, 0, status, std::vector<uint32_t>{0});
    };
    const auto oracle = [&] {
        auto normalize = [&](std::vector<float>& v, uint32_t rows) {
            for (uint32_t r = 0; r < rows; ++r) {
                float ss = 0;
                for (uint32_t j = 0; j < d; ++j) ss += v[r * d + j] * v[r * d + j];
                const float inv = 1.0f / std::sqrt(ss / d + kEps);
                for (uint32_t j = 0; j < d; ++j) v[r * d + j] *= inv;
            }
        };
        auto normalized = x;
        normalize(normalized, streams);
        auto out = normalized;
        std::vector<float> lo(rank), li(rank), gates(width), reduced(d);
        for (uint32_t r = 0; r < rank; ++r) {
            lo[r] = 0.5f * normalized[dim(r)];
            const float s = lo[r] / streams;
            li[r] = s / (1.0f + std::exp(-s));
        }
        if (rank) {
            for (uint32_t i = 0; i < width; ++i) gates[i] = 0.25f * li[i % rank];
            for (const auto* v : {&lo, &li, &gates}) out.insert(out.end(), v->begin(), v->end());
        }
        for (uint32_t i = 0; i < width; ++i) reduced[i % d] += normalized[i] / (1.0f + std::exp(-gates[i]));
        for (auto& f : reduced) f /= streams;
        out.insert(out.end(), reduced.begin(), reduced.end());
        normalize(reduced, 1);
        out.insert(out.end(), reduced.begin(), reduced.end());
        std::vector<float> codes(d);
        for (uint32_t i = 0; i < d; i += 32) {
            float max = 0, sum = 0;
            for (uint32_t j = i; j < i + 32; ++j) { max = std::max(max, std::abs(reduced[j])); sum += reduced[j]; }
            for (uint32_t j = i; j < i + 32; ++j)
                codes[j] = max ? reduced[j] * (127.0f / max) : 0.0f;
            out.push_back(max / 127.0f); out.push_back(sum);
        }
        out.insert(out.end(), codes.begin(), codes.end());
        out.push_back(0);
        return out;
    };
    const auto matches = [&](const std::vector<float>& out, const std::vector<float>& expected) {
        if (out.size() != expected.size() || out.size() <= d) return false;
        const auto first_code = out.size() - d - 1;
        for (size_t i = 0; i < out.size(); ++i) {
            // Compare codes to the unrounded FP32 reference. Only permit two
            // choices near a half-integer, where prior RMS reduction order
            // can shift the value across the tie; retain bitwise repeatability.
            const float tol = i >= first_code && i + 1 < out.size() ? 0.5001f :
                              3e-5f + 3e-6f * std::abs(expected[i]);
            if (!(std::abs(out[i] - expected[i]) <= tol)) {
                std::cerr << "HC fixture " << streams << '/' << rank << '/' << d << " mismatch at "
                          << i << ": " << out[i] << " vs " << expected[i] << '\n';
                return false;
            }
        }
        return true;
    };
    const auto enqueue = [&] {
        for (size_t i = 0; i < ops.size(); ++i) {
            const Launch launch{program + i * sizeof(ops[0]), 1, 0, status};
            check(dev.enqueue_kernel(0, hc_kernel, kWorkgroups * 256, 1, 1, 256, 1, 1, &launch, sizeof(launch)),
                  "HC enqueue failed");
        }
        check(dev.enqueue_kernel(0, rms_kernel, 256, 1, 1, 256, 1, 1, &rms, offsetof(RmsQ8, eps) + sizeof(rms.eps)) &&
              dev.submit_batch(0), "RMS/Q8_1 submit failed");
    };
    const auto wait = [&] { check(dev.wait_idle(0), "HC wait failed"); };
    auto flags = verify_outputs(poison, [&] { enqueue(); wait(); }, read, [&] {
        for (auto& f : x) f = -f;
        upload(input, x);
    }, oracle, matches);
    const auto expected = oracle();
    const double us = measure(poison, enqueue, wait, [&] { return matches(read(), expected); }, flags);
    summary.flags.combine(flags);
    const std::string shape = "{\"hc_streams\":" + std::to_string(streams) + ",\"hc_rank\":" + std::to_string(rank) +
        ",\"d\":" + std::to_string(d) + ",\"hc_workgroups\":" + std::to_string(kWorkgroups) +
        ",\"hidden\":" + (hidden ? "true}" : "false}");
    summary.sample(shape, us, sizeof(float) * (width + d + 2ull * width * rank), peak);
}
} // namespace

int main(int argc, char** argv) try {
    const auto dir = code_path(argc, argv);
    kfd::Device dev;
    std::string why;
    check(dev.init(0.125, 16, &why), why);
    const auto vm = dir + "/vj_universal_vm.hsaco", ar = dir + "/vj_ornith_ar.hsaco";
    load(dev, dir + "/vj_kfd_base.hsaco", 0);
    load(dev, vm, 0);
    load(dev, ar, 0);
    Summary summary;
    const auto hc = kernel(dev, 0, vm, "vj_vm_attn_block", summary);
    const auto rms = kernel(dev, 0, ar, "ornith_rms_quant_q8_kernel", summary);
    const auto peak = peak_gbs(dev.devices().at(0));
    for (auto streams : {1u, 4u}) for (auto rank : {0u, 64u}) {
        bench(dev, hc, rms, streams, rank, 2048, false, summary, peak);
        bench(dev, hc, rms, streams, rank, 3104, true, summary, peak);
    }
    return summary.print("hc_epilogue");
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 4; }
