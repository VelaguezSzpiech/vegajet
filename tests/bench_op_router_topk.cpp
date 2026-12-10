// SPDX-License-Identifier: AGPL-3.0-only
#include "tests/bench_op_common.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include <limits>
#include <numeric>

namespace {
using namespace vjbench;
using vegajet::kfd::Device;
using vegajet::kfd::LoadedKernel;
struct Gemv { uint64_t w, wd, x, xd, out; uint32_t rows, cols; };
struct TopK { uint64_t logits, bias, ids, weights; uint32_t m, e, k, flags; float scale; };
static_assert(sizeof(Gemv) == 48 && offsetof(TopK, scale) == 48);

void run_shape(Device& dev, const LoadedKernel& gemv, const LoadedKernel& topk, uint32_t e, uint32_t k,
               bool sigmoid, bool hidden, double peak, Summary& summary) {
    const uint32_t cols = hidden ? 704 : 1024;
    auto& a = dev.vram_arena(0);
    a.reset();
    std::vector<int8_t> weights(e * cols), x(cols, 1);
    std::vector<uint16_t> wd(e * cols / 32, 0x3000); // FP16 1/8
    std::vector<float> xd(cols / 32, 1.0f), bias(e);
    for (uint32_t r = 0; r < e; ++r) {
        // Repeated rows deliberately tie across waves. The second fixture puts
        // most scores near zero, with dynamically large outliers at both ends.
        const int offset = hidden ? (r == 0 ? 120 : r == e - 1 ? -120 : 0) : int(r % 41) - 20;
        weights[r * cols] = static_cast<int8_t>(offset);
        weights[r * cols + 1] = static_cast<int8_t>(31 - int(r % 63));
        bias[r] = (float(int(r % 17) - 8)) / 256.0f;
    }
    const Gemv g{a.alloc(weights.size()), a.alloc(wd.size() * sizeof(uint16_t)), a.alloc(x.size()),
                 a.alloc(xd.size() * sizeof(float)), a.alloc(e * sizeof(float)), e, cols};
    const uint32_t flags = sigmoid ? uint32_t(vegajet::vm::SigmoidRouter | vegajet::vm::RouterNorm) : 0u;
    const TopK t{g.out, a.alloc(e * sizeof(float)), a.alloc(k * sizeof(uint32_t)), a.alloc(k * sizeof(float)),
                 1, e, k, flags, sigmoid ? 1.25f : 1.0f};
    put(dev, 0, g.w, weights); put(dev, 0, g.wd, wd); put(dev, 0, g.x, x); put(dev, 0, g.xd, xd); put(dev, 0, t.bias, bias);
    const auto poison = [&] {
        const auto nan = std::numeric_limits<float>::quiet_NaN();
        put(dev, 0, g.out, std::vector<float>(e, nan));
        put(dev, 0, t.ids, std::vector<uint32_t>(k, UINT32_MAX));
        put(dev, 0, t.weights, std::vector<float>(k, nan));
    };
    const auto read = [&] {
        auto out = get<float>(dev, 0, g.out, e);
        const auto ids = get<uint32_t>(dev, 0, t.ids, k);
        const auto wts = get<float>(dev, 0, t.weights, k);
        for (auto id : ids) out.push_back(id < e ? float(id) : std::numeric_limits<float>::quiet_NaN());
        out.insert(out.end(), wts.begin(), wts.end());
        return out;
    };
    const auto oracle = [&] {
        std::vector<float> out(e), scores(e), probs(e);
        for (uint32_t r = 0; r < e; ++r) {
            for (uint32_t c = 0; c < cols; ++c) out[r] += float(weights[r * cols + c] * x[c]) * 0.125f;
            const float z = out[r];
            probs[r] = sigmoid ? 1.0f / (1.0f + std::exp(-z)) : z;
            scores[r] = sigmoid ? probs[r] + bias[r] : z;
        }
        std::vector<uint32_t> ids(e);
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](uint32_t i, uint32_t j) { return scores[i] > scores[j]; });
        std::vector<float> raw(k);
        for (uint32_t i = 0; i < k; ++i) {
            out.push_back(float(ids[i]));
            raw[i] = sigmoid ? probs[ids[i]] : std::exp(probs[ids[i]] - probs[ids.front()]);
        }
        const float total = std::accumulate(raw.begin(), raw.end(), 0.0f);
        for (auto w : raw) out.push_back(w / total * t.scale);
        return out;
    };
    const auto eq = [](float out, float expected) { return std::abs(out - expected) < 1e-5f; };
    const auto enqueue = [&] {
        check(dev.enqueue_kernel(0, gemv, ((e + 3) / 4) * 256, 1, 1, 256, 1, 1, &g, sizeof(g)) &&
              dev.enqueue_kernel(0, topk, 256, 1, 1, 256, 1, 1, &t, offsetof(TopK, scale) + sizeof(t.scale)) &&
              dev.submit_batch(0), "router submit failed");
    };
    const auto wait = [&] { check(dev.wait_idle(0), "router wait failed"); };
    auto result = verify(poison, [&] { enqueue(); wait(); }, read, [&] { x[0] = -3; put(dev, 0, g.x, x); }, oracle, eq);
    const auto expected = oracle();
    double us = measure(poison, enqueue, wait, [&] {
        const auto out = read();
        return std::equal(out.begin(), out.end(), expected.begin(), expected.end(), eq);
    }, result);
    summary.flags.combine(result);
    summary.sample("{\"e\":" + std::to_string(e) + ",\"top_k\":" + std::to_string(k) + ",\"k\":" + std::to_string(cols) +
                   ",\"sigmoid_bias\":" + (sigmoid ? "true" : "false") + ",\"hidden\":" + (hidden ? "true}" : "false}"),
                   us, weights.size() + wd.size() * sizeof(uint16_t), peak);
}
} // namespace

int main(int argc, char** argv) try {
    const auto dir = code_path(argc, argv);
    Device dev;
    std::string why;
    check(dev.init(0.125, 16, &why), why);
    const auto quant = dir + "/vj_quant_ops.hsaco", batch = dir + "/vj_vm_batch_ops.hsaco";
    load(dev, dir + "/vj_kfd_base.hsaco", 0);
    load(dev, quant, 0);
    load(dev, batch, 0);
    Summary summary;
    const auto gemv = kernel(dev, 0, quant, "vj_gemv_q8_dp4a_kernel", summary);
    const auto topk = kernel(dev, 0, batch, "vj_vm_batch_router_topk_kernel", summary);
    const double peak = peak_gbs(dev.devices().at(0));
    for (bool sigmoid : {false, true}) {
        for (auto e : {64u, 256u, 512u}) for (auto k : {6u, 8u, 10u, 16u})
            run_shape(dev, gemv, topk, e, k, sigmoid, false, peak, summary);
        run_shape(dev, gemv, topk, 257, 10, sigmoid, true, peak, summary);
    }
    return summary.print("router_topk");
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 4; }
