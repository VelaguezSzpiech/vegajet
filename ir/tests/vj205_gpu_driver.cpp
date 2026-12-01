// SPDX-License-Identifier: AGPL-3.0-only
// The one real-model parity driver behind test_vj205_dense_gpu and
// test_vj205_moe_gpu (VJ-205). It compares an independent CPU IR run against the
// schema-2 KFD executor for the block selected by the arguments, through the
// harness in ir/parity.hpp. Every refusal happens before a device is opened. A
// CPU-only build keeps the host half only (no device code, host-half output).
#include "ir/lower/gguf_adapter.hpp"
#include "ir/parity.hpp"
#include "tests/vj205_fixture.hpp"
#include <charconv>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef VJ205_DEVICE
#include "ir/gpu/exec.hpp"
#include <unistd.h>
#endif

namespace universal::parity {
namespace {
#if defined(VJ205_FAMILY_DENSE) && defined(VJ205_FAMILY_MOE)
#error "define exactly one VJ205_FAMILY_*"
#elif defined(VJ205_FAMILY_DENSE)
constexpr bool kMoe = false;
constexpr const char* kJob = "vj205_dense";
constexpr const char* kTarget = "schema-2 KFD executor";
#elif defined(VJ205_FAMILY_MOE)
constexpr bool kMoe = true;
constexpr const char* kJob = "vj205_moe";
constexpr const char* kTarget = "schema-2 KFD executor";
#else
#error "define VJ205_FAMILY_DENSE or VJ205_FAMILY_MOE"
#endif
// Which blocks a job runs. The rig spec sets these per reference model: Ornith's
// dense trunk layer and its routed MoE layer.
constexpr int kDefaultLayer = 0;
constexpr uint32_t kMaxTokens = 256;

struct Options {
    std::string model;            // empty runs the synthetic fixture (still on the GPU)
    int layer = kDefaultLayer;
    std::vector<uint32_t> tokens; // 1..kMaxTokens
    std::vector<uint32_t> positions;
    std::string reference_path;   // raw LE F32 [tokens,vocab]; defaults to the CPU IR run
    std::string report;
    double cosine_min = kCosineMin;
    double max_abs = 0;           // 0: reported only (owner decision 2026-12-01); > 0 also gates on it
    double arena_mb = 8192;
    uint32_t host_pinned_mb = 64;
    // The GGUF adapter's decode bounds (F32 expansion per tensor / in total). Its 1 GiB / 2 GiB defaults stop
    // even a 0.5B model or one Qwen3-30B-A3B block (output.weight alone is 1.2 GB in F32), so a real-model run
    // names its budget explicitly. Use a 1-layer slice (tools/gguf_slice.py) for large models.
    uint64_t max_tensor_mib = 1024;
    uint64_t max_total_mib = 2048;
};

uint32_t number(const std::string& s, const char* what) {
    uint32_t n = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size())
        throw std::invalid_argument(std::string("invalid ") + what + ": " + s);
    return n;
}
std::vector<uint32_t> list(const std::string& s, const char* what, size_t limit) {
    std::vector<uint32_t> out;
    size_t p = 0;
    while (p <= s.size()) {
        const auto end = s.find(',', p);
        out.push_back(number(s.substr(p, end == std::string::npos ? end : end - p), what));
        if (end == std::string::npos) break;
        p = end + 1;
        if (p == s.size()) throw std::invalid_argument(std::string("trailing comma in ") + what);
    }
    if (out.empty() || out.size() > limit)
        throw std::invalid_argument(std::string(what) + " needs 1.." + std::to_string(limit) + " values");
    return out;
}
double ratio(const std::string& s, const char* what) {
    size_t used = 0;
    double v = 0;
    try { v = std::stod(s, &used); } catch (const std::exception&) { used = 0; }
    if (used != s.size() || !(v > 0) || !(v <= 1)) throw std::invalid_argument(std::string("invalid ") + what + ": " + s);
    return v;
}
uint32_t megabytes(const std::string& s, const char* what, uint32_t low, uint32_t high) {
    const auto n = number(s, what);
    if (n < low || n > high) throw std::invalid_argument(std::string(what) + " outside " + std::to_string(low) + ".." + std::to_string(high));
    return n;
}
void usage() {
    std::cout << "usage: " << (kMoe ? "test_vj205_moe_gpu" : "test_vj205_dense_gpu")
              << " --model FILE --layer N --tokens 1,2,3 [--positions 0,1,2]\n"
                 "       --report out.json [--reference f32.bin] [--cosine-min 0.9999]\n"
                 "       [--arena-mb 8192] [--host-pinned-mb 64] [--max-tensor-mib 1024] [--max-total-mib 2048]\n"
                 "       [--max-abs X]\n"
                 "Compares the independent CPU IR reference against the schema-2 KFD executor for one\n"
                 "block of --model: logit cosine >= --cosine-min at every position (masterplan gate);\n"
                 "max_abs is reported, and also gated only with --max-abs. Full vocabulary, finite,\n"
                 "shape-checked.\n"
                 "Without --model it runs the synthetic " << (kMoe ? "MoE" : "dense") << " fixture (still on the GPU).\n"
                 "Exit: 0 pass, 1 parity/input failure, 2 usage, 77 no device.\n";
}
Options parse(int argc, char** argv) {
    Options o;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") { usage(); std::exit(0); }
        if (!seen.insert(a).second) throw std::invalid_argument("duplicate option: " + a);
        if (i + 1 == argc) throw std::invalid_argument("missing option value: " + a);
        const std::string v = argv[++i];
        if (a == "--model") o.model = v;
        else if (a == "--layer") o.layer = int(megabytes(v, "--layer", 0, 1000000));
        else if (a == "--tokens") o.tokens = list(v, "--tokens", kMaxTokens);
        else if (a == "--positions") o.positions = list(v, "--positions", kMaxTokens);
        else if (a == "--reference") o.reference_path = v;
        else if (a == "--report") o.report = v;
        else if (a == "--cosine-min") o.cosine_min = ratio(v, "--cosine-min");
        else if (a == "--max-abs") {
            o.max_abs = std::strtod(v.c_str(), nullptr);
            if (!(o.max_abs > 0)) throw std::invalid_argument("invalid --max-abs: " + v);
        }
        else if (a == "--arena-mb") o.arena_mb = megabytes(v, "--arena-mb", 256, 60000);
        else if (a == "--host-pinned-mb") o.host_pinned_mb = megabytes(v, "--host-pinned-mb", 1, 4096);
        else if (a == "--max-tensor-mib") o.max_tensor_mib = megabytes(v, "--max-tensor-mib", 1, 49152);
        else if (a == "--max-total-mib") o.max_total_mib = megabytes(v, "--max-total-mib", 1, 49152);
        else throw std::invalid_argument("unknown option: " + a);
    }
    if (o.tokens.empty()) throw std::invalid_argument("--tokens is required");
    if (o.positions.empty()) for (size_t i = 0; i < o.tokens.size(); ++i) o.positions.push_back(uint32_t(i));
    if (o.positions.size() != o.tokens.size()) throw std::invalid_argument("--tokens/--positions length mismatch");
    if (o.report.empty()) throw std::invalid_argument("--report is required");
    return o;
}
// The other FFN family's experts in the compared block are not executed; skipping
// their decode keeps one GPU job inside the time budget without changing the math.
bool skipped_family(const std::string& suffix) {
    // Exact suffix roles: "ffn_gate.weight" is a substring of nothing routed, and
    // "_exps." never matches a dense role.
    const bool dense_ffn = suffix == "ffn_gate.weight" || suffix == "ffn_up.weight" || suffix == "ffn_down.weight" ||
                           suffix == "ffn_gate.bias" || suffix == "ffn_up.bias" || suffix == "ffn_down.bias";
    const bool routed_ffn = suffix.find("_exps.") != std::string::npos ||
                            suffix.compare(0, 11, "ffn_gate_in") == 0;
    // A dense job on a routed layer drops the experts: the layer is then lowered
    // as the dense GQA path, attention included.
    return kMoe ? dense_ffn : routed_ffn;
}
std::vector<float> read_f32(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open --reference " + path);
    const auto bytes = in.tellg();
    if (bytes <= 0 || bytes % 4) throw std::runtime_error("--reference must be a nonempty raw little-endian F32 file");
    std::vector<float> v(size_t(bytes) / 4);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(v.data()), bytes);
    if (!in) throw std::runtime_error("short read on --reference " + path);
    return v;
}
// Host half: load/describe, select only the compared block, prove the block is
// the requested family, and compute the independent CPU reference. No device.
struct Prepared {
    lower::ModelDesc model;
    lower::Lowered lowered;
    CpuBindings bindings;
    std::vector<float> expected;
};
Prepared prepare(const Options& o, Report& report) {
    Prepared p;
    if (o.model.empty()) p.model = fixture::model(kMoe);
    else {
        lower::GgufLoadOptions lo;
        lo.max_tensor_bytes = o.max_tensor_mib << 20;
        lo.max_total_bytes = o.max_total_mib << 20;
        p.model = lower::load_gguf(o.model, lo);
    }
    auto& c = p.model.config;
    std::cout << kJob << ": " << (o.model.empty() ? "synthetic " + std::string(kMoe ? "MoE" : "dense") + " fixture" : "reference model")
              << " model_type=" << c.model_type << " layers=" << c.num_hidden_layers << " hidden=" << c.hidden_size
              << " heads=" << c.num_attention_heads << "/" << c.num_key_value_heads << "x" << c.head_dim
              << " vocab=" << c.vocab_size << " experts=" << c.num_local_experts << " top_k=" << c.num_experts_per_tok
              << " qk_norm=" << int(c.qk_norm) << " layer=" << o.layer << " tokens=" << o.tokens.size() << '\n';
    if (uint32_t(o.layer) >= c.num_hidden_layers)
        throw std::runtime_error("--layer " + std::to_string(o.layer) + " outside 0.." + std::to_string(c.num_hidden_layers - 1));
    for (auto t : o.tokens) if (t >= c.vocab_size) throw std::runtime_error("token id outside the vocabulary");
    for (auto pos : o.positions) if (pos > 1048576) throw std::runtime_error("position out of range");
    // Drop the other family's FFN in the compared block before lowering, so the
    // decoder does not pay (seconds per 122B-class block) for tensors this job
    // never executes. A routed block whose experts are dropped is exactly the
    // dense GQA path, so the dense job can also cover a hybrid model's trunk.
    const bool routed_block = p.model.tensors.count("blk." + std::to_string(o.layer) + ".ffn_gate_exps.weight") != 0;
    if (kMoe && !routed_block && !o.model.empty())
        throw std::runtime_error("blk." + std::to_string(o.layer) +
                                 " has no routed experts: pass the routed layer the rig spec names for VJ-205 MoE");
    std::vector<std::string> drop;
    const std::string prefix = "blk." + std::to_string(o.layer) + ".";
    for (const auto& t : p.model.tensors)
        if (t.first.compare(0, prefix.size(), prefix) == 0 && skipped_family(t.first.substr(prefix.size()))) drop.push_back(t.first);
    if (!kMoe && routed_block) {
        // Dropping the experts of a routed block leaves Qwen3-MoE's per-head Q/K
        // RMSNorm weights that a dense configuration would never consume.
        for (const char* name : {"attn_q_norm.weight", "attn_k_norm.weight"})
            if (p.model.tensors.count(prefix + name)) drop.push_back(prefix + name);
    }
    for (const auto& name : drop) p.model.tensors.erase(name);
    p.lowered = lower::lower_model(p.model, uint32_t(o.tokens.size()));
    p.bindings = p.lowered.weights;
    p.bindings[p.lowered.tokens] = CpuTensor::integers({o.tokens.size()}, o.tokens);
    p.bindings[p.lowered.positions] = CpuTensor::integers({o.positions.size()}, o.positions);
    CpuState state;
    p.expected = interpret(p.lowered.graph, p.bindings, state).at(p.lowered.logits).f32;
    std::string source = "CPU IR";
    if (!o.reference_path.empty()) {
        source = o.reference_path;
        auto supplied = read_f32(o.reference_path);
        // A dump from the full model must still be the CPU IR's own tensor; a
        // disagreement here is a harness failure, not a GPU verdict.
        if (supplied.size() != p.expected.size())
            throw std::runtime_error("--reference holds " + std::to_string(supplied.size()) + " F32, the CPU IR logits hold " +
                                     std::to_string(p.expected.size()));
        const auto check = compare_case(kMoe ? "moe" : "dense", "blk." + std::to_string(o.layer), "CPU IR", source,
                                        p.expected, supplied, uint32_t(o.tokens.size()), c.vocab_size,
                                        kCosineMin, kAbsoluteTolerance);  // CPU vs CPU: stays strict
        if (!check.pass) throw std::runtime_error("--reference disagrees with the CPU IR up to the GPU tolerance: " + check.reason);
    }
    report.model_sha256 = external_sha256(o.model, report.model_digest_tool);
    if (report.model_sha256.empty() && !o.model.empty()) report.model_digest_tool += "; no external digest";
    return p;
}
// Synthetic routed family: every expert class must be selectable from some token,
// or a routing bug could hide behind an always-selected expert. Host-side only.
void routing_coverage(const Prepared& p, const Options& o) {
    const auto& c = p.model.config;
    std::set<uint32_t> selected;
    for (uint32_t seed = 0; seed < 1024 && selected.size() < size_t(c.num_local_experts); ++seed) {
        std::vector<uint32_t> tokens(o.tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = (seed * 37 + uint32_t(i) * 11 + 5) % c.vocab_size;
        auto b = p.lowered.weights;
        b[p.lowered.tokens] = CpuTensor::integers({tokens.size()}, tokens);
        b[p.lowered.positions] = CpuTensor::integers({tokens.size()}, o.positions);
        CpuState state;
        const auto out = interpret(p.lowered.graph, b, state);
        for (const auto& n : p.lowered.graph.nodes)
            if (n.kind == OpKind::MoERouter) for (auto id : out.at(n.outputs[0]).u32) selected.insert(id);
    }
    if (selected.size() != size_t(c.num_local_experts))
        throw std::runtime_error("synthetic coverage reached only " + std::to_string(selected.size()) + " of " +
                                 std::to_string(c.num_local_experts) + " experts");
    std::cout << kJob << ": routing coverage " << selected.size() << "/" << c.num_local_experts << " experts selectable\n";
}
} // namespace

int run(int argc, char** argv) {
    try {
        const auto o = parse(argc, argv);
        Report report;
        report.job = kJob;
        report.model = o.model;
        report.reference = o.reference_path.empty() ? "CPU IR" : o.reference_path;
        report.target = kTarget;
        auto p = prepare(o, report);
        const auto vocab = uint32_t(p.lowered.graph.values[p.lowered.logits].shape[1]);
        const auto layer = "blk." + std::to_string(o.layer);
        if (kMoe && o.model.empty()) routing_coverage(p, o); // before any device work
#ifndef VJ205_DEVICE
        report.cases.push_back(compare_case(kMoe ? "moe" : "dense", layer, report.reference, "CPU IR", p.expected,
                                            p.expected, uint32_t(o.tokens.size()), vocab, o.cosine_min,
                                            o.max_abs > 0 ? o.max_abs : kNoAbsoluteLimit));
        // Evaluate BEFORE writing: the report's top-level pass/reason are set by evaluate() (rig 2026-12-01: the
        // file said "pass": false while every case passed and the job exited 0).
        const bool host_ok = evaluate(report, o.cosine_min);
        if (!write_file(o.report, to_json(report))) throw std::runtime_error("cannot write " + o.report);
        std::cout << kJob << ": host half " << (host_ok ? "PASS" : "FAIL") << " (" << p.expected.size()
                  << " logits, reference only, no device)\n";
        return host_ok ? 0 : 1;
#else
        if (access("/dev/kfd", R_OK | W_OK) != 0) {
            std::cout << "SKIP: no KFD device\n";
            return 77;
        }
        universal::gpu::BindOptions options;
        options.allow_f16_kv = true;
        auto program = universal::gpu::bind(p.lowered.graph, options);
        vegajet::kfd::Runtime runtime;
        std::string error;
        if (!runtime.init(o.arena_mb / 1024, o.host_pinned_mb, &error)) throw std::runtime_error("KFD runtime init: " + error);
        // load_hsaco takes a path: resolve the modules in VEGAJET_HSACO_DIR (or the runtime's default hsaco dir),
        // not the working directory, and keep the loader's own reason.
        const std::string hsaco_dir = vegajet::kfd::resolve_hsaco_dir("");
        for (const char* module : {"vj_kfd_base.hsaco", "vj_universal_vm.hsaco"}) {
            const std::string path = hsaco_dir + "/" + module;
            if (!runtime.load_hsaco(0, path, &error))
                throw std::runtime_error("load " + path + ": " + (error.empty() ? "module load or resource gate failed" : error));
        }
        universal::gpu::Executor executor(runtime, 0, std::move(program));
        report.cases.push_back(compare_case(kMoe ? "moe" : "dense", layer, report.reference, kTarget, p.expected,
                                            executor.run(p.bindings).at(p.lowered.logits).f32,
                                            uint32_t(o.tokens.size()), vocab, o.cosine_min,
                                            o.max_abs > 0 ? o.max_abs : kNoAbsoluteLimit));
        for (size_t i = 0; i < report.cases[0].positions.size(); ++i) {
            const auto& x = report.cases[0].positions[i];
            std::cout << "  position " << i << " cosine=" << x.cosine << " max_abs=" << x.max_abs
                      << (x.pass ? " pass" : " FAIL") << '\n';
        }
        const bool device_ok = evaluate(report, o.cosine_min);  // sets report.pass/reason before the write
        if (!write_file(o.report, to_json(report))) throw std::runtime_error("cannot write " + o.report);
        if (!device_ok) {
            std::cerr << kJob << " FAIL: " << report.reason << '\n';
            return 1;
        }
        std::cout << kJob << " PASS: worst cosine=" << report.cases[0].worst_cosine << " >= " << o.cosine_min
                  << " at every position of " << o.tokens.size() << " over vocab " << vocab
                  << ", max_abs=" << report.cases[0].max_abs << ", report=" << o.report << '\n';
        return 0;
#endif
    } catch (const std::invalid_argument& e) {
        std::cerr << kJob << ": " << e.what() << '\n';
        usage();
        return 2;
    } catch (const std::exception& e) {
        std::cerr << kJob << " FAIL: " << e.what() << '\n';
        return 1;
    }
}
} // namespace universal::parity

int main(int argc, char** argv) { return universal::parity::run(argc, argv); }
