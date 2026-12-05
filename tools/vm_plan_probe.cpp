// SPDX-License-Identifier: AGPL-3.0-only
// vj_vm_plan_probe: what the universal VM engine would do with a model, on the CPU, without /dev/kfd and without
// uploading a byte. Runs the real executor (format choice) and the real VmEngine setup (token plan, TP split, value
// layout, descriptor binding, every weight's device image) on a MockBackend that drops the weight bytes, then prints the chosen formats, the plan
// summary, the engine's named gaps and every rank's weight bytes.
//   vj_vm_plan_probe <model.GGUF | first split> [--tp N] [--ctx T] [--budget-gib G]
#include "core/server.hpp"
#include "core/universal_executor.hpp"
#include "core/vm_engine.hpp"
#include "core/quant_repacker.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace {
// Builds every device image (so expert strides and planes are set exactly as on the GPU) but keeps only small
// writes (descriptors, state, tables): weight bytes are dropped, so a 90 GB model probes in flat host memory.
class ProbeBackend : public vegajet::vmengine::MockBackend {
  public:
    using MockBackend::MockBackend;
    bool upload(uint32_t rank, uint64_t va, const void* src, size_t bytes, std::string* why) override {
        if (bytes > (1u << 20)) return true;
        return MockBackend::upload(rank, va, src, bytes, why);
    }
};
}  // namespace

int main(int argc, char** argv) {
    namespace ve = vegajet::vmengine;
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model> [--tp N] [--ctx T] [--budget-gib G]\n", argv[0]);
        return 2;
    }
    uint32_t tp = 3, ctx = 4096;
    double budget_gib = 30.0;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--tp")) tp = static_cast<uint32_t>(std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--ctx")) ctx = static_cast<uint32_t>(std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--budget-gib")) budget_gib = std::atof(argv[i + 1]);
    }
    // a virtual arena per rank, large enough for any model the probe is asked about (never touched)
    auto be = std::make_shared<ProbeBackend>(tp, 64ull << 30, [](const std::vector<int32_t>&) { return 0; });
    ve::Options vo;
    vo.tp = tp;
    vo.ctx = ctx;
    vo.tokenize = [](const vegajet::serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    vegajet::universal::ExecutorOptions o;
    o.artifact = argv[1];
    o.tp = tp;
    o.ctx = ctx;
    o.vram_budget_bytes = static_cast<uint64_t>(budget_gib * double(1ull << 30));
    o.engine_factory = ve::make_factory(vo, be);
    std::string err;
    auto ex = vegajet::universal::open_executor(o, &err);
    if (!ex) {
        std::printf("open_executor: %s\n", err.c_str());
        o.engine_factory = nullptr;  // validate only: the format decision and its note
        if (auto v = vegajet::universal::open_executor(o, &err))
            std::printf("formats: dense %s, experts %s\nexpert note: %s\n",
                        vegajet::quant::native_format_name(v->formats().dense),
                        vegajet::quant::native_format_name(v->formats().expert), v->formats().expert_note.c_str());
        return 1;
    }
    std::printf("arch %s  formats: dense %s, experts %s\n", ex->description().arch.c_str(),
                vegajet::quant::native_format_name(ex->formats().dense),
                vegajet::quant::native_format_name(ex->formats().expert));
    if (!ex->formats().expert_note.empty()) std::printf("expert note: %s\n", ex->formats().expert_note.c_str());
    if (!ex->ok()) {
        std::printf("refused: %s\n", ex->refusal().describe().c_str());
        return 1;
    }
    const auto* eng = dynamic_cast<const ve::VmEngine*>(ex->engine());
    if (!eng) {
        std::printf("no engine attached: %s\n", err.c_str());
        return 1;
    }
    std::printf("plan: %s\n", eng->plan().summary().c_str());
    for (const auto& g : eng->gaps()) std::printf("gap: %s\n", g.c_str());
    const auto& st = eng->replicas()[0]->st;
    for (size_t t = 0; t < st.size(); ++t)
        std::printf("rank %zu: weights %.2f GiB (hot %.2f GiB), values %.1f MiB\n", t, double(st[t].weight_bytes) / (1ull << 30),
                    double(st[t].hot_bytes) / (1ull << 30), double(st[t].values_bytes) / (1ull << 20));
    return 0;
}
