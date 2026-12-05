// SPDX-License-Identifier: AGPL-3.0-only
// The nine qwen4exp-family opcodes (core/vm_interp_qwen4exp.cpp) are dispatched by vminterp::run_op and reported as
// implemented by unsupported(); ArTile stays a backend (cross-rank) op. One HcPost check pins the raw-inject
// contract: the plan passes the unscaled inject projection and hc_post_weight_gated applies the 1/hc once.
#include "core/vm_interp.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    using namespace vegajet;
    const std::vector<vm::Opcode> ops = {vm::HcNorm, vm::HcActScale, vm::HcReduce, vm::HcPost, vm::GdnConv,
                                         vm::GdnDelta, vm::GatedDelta, vm::PleGate, vm::PleConv, vm::ArTile};
    std::vector<vm::VjVmOpDesc> program;
    for (auto op : ops) {
        vm::VjVmOpDesc d{};
        d.opcode = op;
        program.push_back(d);
    }
    const auto missing = vminterp::unsupported(program);
    if (missing.size() != 1 || missing[0] != "ArTile") {
        std::printf("FAIL: unsupported() lists %zu opcodes, expected only ArTile\n", missing.size());
        return 1;
    }
    // HcPost, gated form: streams[h][i] += out[i] * 2 * sigmoid(inject[h] / hc), inject passed raw.
    constexpr uint32_t hc = 4, d = 8;
    std::vector<float> out(d);
    const std::vector<float> inject = {0.5f, -1.0f, 2.0f, 0.0f};
    for (uint32_t i = 0; i < d; ++i) out[i] = 0.25f * float(i + 1);
    vminterp::Memory mem;
    float* streams = reinterpret_cast<float*>(mem.add_region(0x1000, hc * d * 4));
    for (uint32_t i = 0; i < hc * d; ++i) streams[i] = 1.0f;
    std::memcpy(mem.add_region(0x2000, d * 4), out.data(), d * 4);
    std::memcpy(mem.add_region(0x3000, hc * 4), inject.data(), hc * 4);
    vm::VjVmOpDesc post{};
    post.opcode = vm::HcPost;
    post.ptr0 = 0x1000;
    post.ptr1 = 0x2000;
    post.ptr2 = 0x3000;
    post.rows = hc;
    post.cols = d;
    std::string why;
    if (!vminterp::run_op(mem, post, &why)) {
        std::printf("FAIL: HcPost: %s\n", why.c_str());
        return 1;
    }
    double worst = 0.0;
    for (uint32_t h = 0; h < hc; ++h)
        for (uint32_t i = 0; i < d; ++i) {
            const double w = 2.0 / (1.0 + std::exp(-double(inject[h]) / hc));
            worst = std::fmax(worst, std::fabs(double(streams[h * d + i]) - (1.0 + double(out[i]) * w)));
        }
    if (worst > 1e-6) {
        std::printf("FAIL: HcPost max error %.3g (raw inject scaled once by 1/hc)\n", worst);
        return 1;
    }
    std::printf("PASS qwen4exp opcodes dispatched by run_op (ArTile backend-only); HcPost raw-inject max err %.2g\n",
                worst);
    return 0;
}
