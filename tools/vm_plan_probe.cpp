// SPDX-License-Identifier: AGPL-3.0-only
// vj_vm_plan_probe: what the universal VM engine would do with a model, on the CPU, without /dev/kfd and without
// uploading a byte. Runs the real executor (format choice) and the real VmEngine setup (token plan, TP split, value
// layout, descriptor binding, every weight's device image) on a MockBackend that drops the weight bytes, then prints the chosen formats, the plan
// summary, the engine's named gaps and every rank's weight bytes.
//   vj_vm_plan_probe <model.GGUF | first split> [--tp N] [--ctx T] [--budget-gib G] [--weights] [--dump-dispatches out.json]
//                    [--straight]
// --straight: the probe backend answers name() == "kfd" and computes() == true, so VmEngine runs its KFD-only straight-line M=1 rewrite (kernel
// objects are the mock's fake handles), then prints every rank's final M=1 dispatches from the head launch on: symbol,
// grid_x (work-items), wg_x, the 32-byte kernarg slot words, launch_is_straight kind and the HeadStraightDesc fields.
#include "core/server.hpp"
#include "core/spec_discovery.hpp"
#include "core/universal_executor.hpp"
#include "core/vm_engine.hpp"
#include "core/vm_layer_program.hpp"
#include "core/vm_lower_bailingmoe3.hpp"
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_vm_straight_desc.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>

namespace {
// The static token plan of an admitted description: launches per kernel, op count, every named gap with its layers.
void print_plan(const char* what, const vegajet::vmplan::TokenPlan& p) {
    namespace vp = vegajet::vmplan;
    std::printf("%s: %s\n", what, p.summary().c_str());
    uint32_t per[16] = {}, ops = 0;
    for (const auto& l : p.launches) {
        ++per[static_cast<uint32_t>(l.kernel) & 15u];
        ops += static_cast<uint32_t>(l.ops.size());
    }
    std::printf("  %u ops;", ops);
    for (uint32_t k = 0; k < 16; ++k)
        if (per[k]) std::printf(" %s x%u", vp::kernel_name(static_cast<vp::Kernel>(k)), per[k]);
    std::printf("%s%s\n", p.replicate_mixer ? "; replicated mixer" : "",
                p.max_ctx ? ("; max ctx " + std::to_string(p.max_ctx)).c_str() : "");
    for (const auto& m : p.missing) {
        std::string layers;
        for (size_t i = 0; i < m.layers.size(); ++i) layers += (i ? "," : "") + std::to_string(m.layers[i]);
        std::printf("  missing: %s%s%s\n", m.capability.c_str(), layers.empty() ? "" : " on layers ", layers.c_str());
    }
}

// Builds every device image (so expert strides and planes are set exactly as on the GPU) but keeps only small
// writes (descriptors, state, tables): weight bytes are dropped, so a 90 GB model probes in flat host memory.
class ProbeBackend : public vegajet::vmengine::MockBackend {
  public:
    using MockBackend::MockBackend;
    bool as_kfd = false;
    std::string name() const override { return as_kfd ? "kfd" : MockBackend::name(); }
    // VmEngine resolves its optional kernels and runs the straight-line rewrite only on a computing backend; the probe
    // never steps a token, so this only changes setup.
    bool computes() const override { return as_kfd || MockBackend::computes(); }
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
    bool by_role = false;
    bool dump_launches = false;
    bool straight = false;
    const char* dump = nullptr;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--weights")) by_role = true;
        if (!std::strcmp(argv[i], "--launches")) dump_launches = true;
        if (!std::strcmp(argv[i], "--straight")) straight = true;
    }
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--weights") || !std::strcmp(argv[i], "--straight") ||
            !std::strcmp(argv[i], "--launches")) { --i; continue; }
        if (!std::strcmp(argv[i], "--dump-dispatches")) dump = argv[i + 1];
        if (!std::strcmp(argv[i], "--tp")) tp = static_cast<uint32_t>(std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--ctx")) ctx = static_cast<uint32_t>(std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--budget-gib")) budget_gib = std::atof(argv[i + 1]);
    }
    // a virtual arena per rank, large enough for any model the probe is asked about (never touched)
    auto be = std::make_shared<ProbeBackend>(tp, 64ull << 30, [](const std::vector<int32_t>&) { return 0; });
    be->as_kfd = straight;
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
    // The speculative cascade the CLI hands the engine (cli/universal_cmd.cpp), decided from metadata alone. Without it
    // the engine sees an empty SpecPlan and reports mtp=0 for a model that carries a nextn block, which is what the
    // probe printed before: the discovery was never wired into this tool.
    vegajet::spec::SpecPlan spec_plan{};
    {
        vegajet::GgufFile gf;
        vegajet::blueprint::Description d0;
        std::string derr;
        if (gf.open(argv[1]) && vegajet::blueprint::describe(gf, d0, &derr)) spec_plan = vegajet::spec::discover_speculation(gf, d0, "");
    }
    vo.spec_plan = spec_plan;
    o.engine_factory = ve::make_factory(vo, be);
    std::string err;
    auto ex = vegajet::universal::open_executor(o, &err);
    if (!ex) {
        std::printf("open_executor: %s\n", err.c_str());
        o.engine_factory = nullptr;  // validate only: the format decision and its note
        if (auto v = vegajet::universal::open_executor(o, &err)) {
            std::printf("formats: dense %s, experts %s\nexpert note: %s\n",
                        vegajet::quant::native_format_name(v->formats().dense),
                        vegajet::quant::native_format_name(v->formats().expert), v->formats().expert_note.c_str());
            const auto& d = v->description();
            std::printf("arch %s (blueprint %s): %u layers + %u nextn\n", d.arch.c_str(), d.blueprint.c_str(),
                        d.dims.n_layers, d.dims.nextn_layers);
            for (const auto& n : d.notes) std::printf("  note: %s\n", n.c_str());
            if (v->ok()) {
                print_plan("plan", vegajet::vmplan::build_token_plan(d, v->formats().expert, tp));
                if (vegajet::vmplan::is_kda_mla_family(d) && d.dims.nextn_layers)
                    print_plan("nextn plan", vegajet::vmplan::lower_bailingmoe3_mtp(d, v->formats().expert, tp));
            } else {
                std::printf("refused: %s\n", v->refusal().describe().c_str());
            }
        }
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
    if (dump_launches) {  // per-launch listing: kernel, layer and every op with its io (debugging a rewrite)
        for (size_t li = 0; li < eng->plan().launches.size(); ++li) {
            const auto& l = eng->plan().launches[li];
            std::printf("  L%-4zu %-26s layer %-3d", li, vegajet::vmplan::kernel_name(l.kernel), l.layer);
            for (size_t k = 0; k < l.ops.size(); ++k) {
                if (l.ops[k] == vegajet::vm::GridBarrier) {
                    std::printf(" |");
                    continue;
                }
                std::printf(" %s", l.io[k].c_str());
            }
            std::printf("\n");
        }
    }
    for (const auto& g : eng->gaps()) std::printf("gap: %s\n", g.c_str());
    // The cascade the engine was handed, so a draft plan that never reaches r0.mtp is visible here instead of only in
    // the live server's ledger line.
    {
        std::string casc;
        for (const auto d : spec_plan.cascade) casc += (casc.empty() ? "" : ",") + std::string(vegajet::spec::drafter_name(d));
        std::string ids;
        for (const auto id : spec_plan.mtp_layer_ids) ids += (ids.empty() ? "" : ",") + std::to_string(id);
        std::printf("spec: cascade=[%s] mtp=%u mtp_blocks=[%s] shortlist=%u ring=%u/%u kv_truncate=%u\n",
                    casc.empty() ? "none" : casc.c_str(), spec_plan.mtp_layers, ids.c_str(), spec_plan.shortlist_rows,
                    unsigned(spec_plan.state_ring), spec_plan.state_ring_slots, unsigned(spec_plan.kv_truncate));
        if (vegajet::vmplan::is_kda_mla_family(ex->description()) && ex->description().dims.nextn_layers) {
            // the same expert format the engine uploads and plans the nextn block with (vm_engine.cpp native_format)
            const auto mefmt = std::getenv("VEGAJET_MTP_EXPERT_Q8") ? ex->formats().dense
                                                                  : vegajet::quant::NativeFormat::VJ_Q4_DOT8;
            print_plan("nextn plan", vegajet::vmplan::lower_bailingmoe3_mtp(ex->description(), mefmt, /*tp=*/1));
        }
    }
    const auto& st = eng->replicas()[0]->st;
    for (size_t t = 0; t < st.size(); ++t)
        std::printf("rank %zu: weights %.2f GiB (hot %.2f GiB), values %.1f MiB\n", t, double(st[t].weight_bytes) / (1ull << 30),
                    double(st[t].hot_bytes) / (1ull << 30), double(st[t].values_bytes) / (1ull << 20));
    if (dump) {  // every rank's standalone dispatches with their exact kernarg bytes (audit_ling_abi.py)
        std::FILE* f = std::fopen(dump, "w");
        if (!f) {
            std::printf("cannot write %s\n", dump);
            return 1;
        }
        std::fprintf(f, "{\"tp\": %zu, \"ranks\": [", st.size());
        for (size_t t = 0; t < st.size(); ++t) {
            std::fprintf(f, "%s\n {\"rank\": %zu, \"dispatches\": [", t ? "," : "", t);
            const auto& sd = st[t].standalone;
            for (size_t j = 0; j < sd.size(); ++j) {
                const auto& d = sd[j];
                const auto& tl = st[t].launches[d.launch];
                std::fprintf(f,
                             "%s\n  {\"launch\": %zu, \"layer\": %d, \"symbol\": \"%s\", \"object\": \"%s\", "
                             "\"grid_x\": %u, \"grid_y\": %u, \"wg_x\": %u, \"kernarg_bytes\": %u, "
                             "\"aql_grid_x\": %u, \"aql_grid_y\": %u, \"aql_wg_x\": %u, \"aql_direct_bytes\": %u, "
                             "\"args\": \"",
                             j ? "," : "", d.launch, d.layer, d.symbol.c_str(), d.object.c_str(), d.grid_x, d.grid_y,
                             d.wg_x, d.kernarg_bytes, tl.grid_x, tl.grid_y, unsigned(tl.workgroup_x), tl.direct_bytes);
                if (st[t].standalone_args && j < st[t].standalone_args->size())
                    for (uint8_t b : (*st[t].standalone_args)[j]) std::fprintf(f, "%02x", b);
                std::fprintf(f, "\"}");
            }
            std::fprintf(f, "\n ]}");
        }
        std::fprintf(f, "\n]}\n");
        std::fclose(f);
        std::printf("dispatches: %zu standalone per rank written to %s\n", st.empty() ? size_t(0) : st[0].standalone.size(), dump);
    }
    if (straight) {  // the M=1 dispatches from the LM head launch on, as the KFD backend would enqueue them
        const auto& plan = eng->plan();
        for (size_t t = 0; t < st.size(); ++t) {
            const auto& s = st[t];
            std::map<uint64_t, std::string> names;
            for (const auto& kv : be->state()[t].kernels) names[kv.second] = kv.first;
            std::printf("rank %zu: %zu M=1 dispatches for %zu plan launches, straight matched %u, head_dispatches %u, "
                        "head_sharded %d row0 %llu, tropical %d, bar %d, ar_host %zu, straight_all_ar %d\n",
                        t, s.launches.size(), plan.launches.size(), s.straight_launches_matched, unsigned(s.head_dispatches),
                        int(s.head_sharded), static_cast<unsigned long long>(s.head_row0),
                        int(s.has_device_tropical_argmax), int(s.bar != 0), s.ar_host.size(), int(s.straight_all_ar));
            const size_t n = s.launches.size();
            const size_t first = n > 3 ? n - 3 : 0;
            for (size_t i = first; i < n; ++i) {
                const auto& tl = s.launches[i];
                const size_t pi = i < s.launch_plan_li.size() ? s.launch_plan_li[i] : i;
                const uint8_t kind = i < s.launch_is_straight.size() ? s.launch_is_straight[i] : 0;
                const auto it = names.find(tl.kernel_object);
                uint64_t w0 = 0, w16 = 0;
                uint32_t w8 = 0, w12 = 0;
                if ((i + 1) * vegajet::vmengine::kKernargBytes <= s.kernarg_host.size()) {
                    const uint8_t* ka = s.kernarg_host.data() + i * vegajet::vmengine::kKernargBytes;
                    std::memcpy(&w0, ka, 8);
                    std::memcpy(&w8, ka + 8, 4);
                    std::memcpy(&w12, ka + 12, 4);
                    std::memcpy(&w16, ka + 16, 8);
                }
                std::printf("  D%-4zu plan L%-4zu %-10s layer %-3d %-26s grid_x %u (= %u WG x %u) kernarg %u B "
                            "{+0 0x%llx, +8 %u, +12 0x%x, +16 0x%llx} %s\n",
                            i, pi, vegajet::vmplan::kernel_name(plan.launches[pi].kernel), plan.launches[pi].layer,
                            it != names.end() ? it->second.c_str() : "?", tl.grid_x,
                            tl.workgroup_x ? tl.grid_x / tl.workgroup_x : 0u, unsigned(tl.workgroup_x),
                            tl.direct_kernarg ? tl.direct_bytes : vegajet::vmengine::kKernargBytes,
                            static_cast<unsigned long long>(w0), w8, w12, static_cast<unsigned long long>(w16),
                            kind == 2 ? "straight kind 2 (+12 = (token's last AR epoch << 2) | bar_sense, per token)"
                            : kind == 1 ? "straight kind 1" : vegajet::vmplan::is_standalone(plan.launches[pi].kernel)
                                ? (tl.direct_kernarg ? "standalone (direct by-value struct)"
                                                     : "standalone WITHOUT direct struct: KFD enqueues this 32 B VM slot")
                                : "bytecode (+8 = GPU ops run)");
                if (kind && w0 >= s.straight_desc_va &&
                    w0 - s.straight_desc_va + sizeof(vegajet::vm::HeadStraightDesc) <= s.straight_desc_host.size() &&
                    it != names.end() && it->second.rfind("vj_vm_head_straight", 0) == 0) {
                    vegajet::vm::HeadStraightDesc hd;
                    std::memcpy(&hd, s.straight_desc_host.data() + (w0 - s.straight_desc_va), sizeof hd);
                    std::printf("        HeadStraightDesc(%zu B): hc %u, d %u, vocab_local %u, row0 %u, eps %g, tp_n %u, me %u, "
                                "hcq 0x%llx, hcs 0x%llx, lm_w 0x%llx, lm_s 0x%llx, part_val 0x%llx (logits_va), part_idx +%llu, "
                                "out_next 0x%llx, bar_base 0x%llx\n",
                                sizeof hd, hd.hc_out.hc, hd.d, hd.vocab_local, hd.row0, double(hd.eps), hd.tp_n, hd.me,
                                static_cast<unsigned long long>(hd.hcq), static_cast<unsigned long long>(hd.hcs),
                                static_cast<unsigned long long>(hd.lm_w), static_cast<unsigned long long>(hd.lm_s),
                                static_cast<unsigned long long>(hd.part_val),
                                static_cast<unsigned long long>(hd.part_idx - hd.part_val),
                                static_cast<unsigned long long>(hd.out_next), static_cast<unsigned long long>(hd.bar_base));
                    for (uint32_t c = 0; c < hd.tp_n && c < 4u; ++c)
                        std::printf("        peer %u: pair 0x%llx flag 0x%llx\n", c,
                                    static_cast<unsigned long long>(hd.peer_pair[c]),
                                    static_cast<unsigned long long>(hd.peer_flag[c]));
                }
            }
        }
    }
    if (by_role && !st.empty()) {  // rank 0's allocation by tensor role (blk.N. stripped) and split mode
        std::map<std::string, std::pair<uint64_t, uint32_t>> roles;
        for (const auto& w : st[0].weights) {
            std::string r = w.name;
            if (!r.compare(0, 4, "blk.")) r = r.substr(r.find('.', 4) + 1);
            auto& e = roles[r + (w.split == 0 ? " [rep]" : w.split == 1 ? " [rows]" : " [K]")];
            e.first += w.bytes;
            ++e.second;
        }
        for (const auto& kv : roles)
            std::printf("  rank0 %-44s %4u tensors %9.1f MiB\n", kv.first.c_str(), kv.second.second,
                        double(kv.second.first) / (1ull << 20));
    }
    return 0;
}
