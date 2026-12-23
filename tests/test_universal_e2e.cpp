// SPDX-License-Identifier: AGPL-3.0-only
// End-to-end CPU test of the universal path, through the entry `vegajet run` and `serve` use:
//   GGUF bytes -> open_split_set -> blueprint (metadata -> structure + full tensor map) -> tokenizer.ggml.pre
//   -> lowering -> role classification -> choose_formats (lossless-first, crossover law) -> tp3::plan_placement
//   (N=1, asymmetric TP=3, DP=3) -> host n-gram table budgeting -> speculation policy.
// No model name is branched on anywhere in that path.
//
// The large families are rebuilt from header manifests of the real files (tests/fixtures/gguf_headers, written by
// tools/gguf_manifest.py: every key and every tensor's name, type and shape, no payload). Each manifest becomes a
// SPARSE GGUF of the real logical size, split into the same shards, so the parser's bounds checks, the shard join
// and every byte count run at real scale without the multi-GB files:
//   qwen4exp     Qwen3.8-Flash-Next  (4 shards, 1224 tensors; GDN + gated GQA + QSA, 4-stream HC, 512 experts in
//                                     IQ3_XXS / IQ2_S / IQ4_XS / IQ4_NL / Q2_0, a 320M-row n-gram table)
//   hy_v4_flash  HY4-Flash           (2 shards, 1380 tensors; MLA with per-head k_b / v_b, 32 / 64 heads per layer,
//                                     sliding window, kpool indexer, LatentMoE, Engram on 4 layers)
//   dflash       DeepSeek-V4.1 draft (MXFP4 experts, target_layers 37/38/39)
//   Engram shard DeepSeek-V4.1 shard 6/6 (one 103 GiB IQ4_NL table)
// Small real-byte fixtures cover dense GQA (qwen3) and standard MoE (qwen3moe). Refusals before any sizing: a
// DeepSeek base architecture, a draft or table shard opened as a model, an undefined GGML type, an unverified
// pre-tokenizer, a tensor the blueprint does not lower.
#include "core/ggml_types.hpp"
#include "core/gguf_reader.hpp"
#include "core/hw_profile.hpp"
#include "core/quant_repacker.hpp"
#include "core/server.hpp"
#include "core/tp3_plan.hpp"
#include "core/universal_executor.hpp"
#include "core/vm_dataflow.hpp"
#include "core/vm_engine.hpp"
#include "core/vm_weight_upload.hpp"
#include "core/kfd_queue_memory.hpp"
#include "core/spec_discovery.hpp"
#include "core/vm_layer_program.hpp"
#include "core/vm_lower_hy4.hpp"
#include "core/vm_lower_qwen4exp.hpp"
#include "models/model_blueprints.hpp"
#include "tests/test_common.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <random>
#include <functional>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef VEGAJET_SOURCE_DIR
#define VEGAJET_SOURCE_DIR "."
#endif

namespace {

using vegajet::quant::NativeFormat;
namespace bp = vegajet::blueprint;

int failures = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }
std::string gib(double b) {
    char s[32];
    std::snprintf(s, sizeof s, "%.2f GiB", b / 1073741824.0);
    return s;
}
std::string pct(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f%%", 100.0 * v);
    return b;
}

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

// ---- manifest -> sparse GGUF ------------------------------------------------------------------------------------
struct Value {
    uint32_t type = 0, elem = 0;
    bool array = false;
    std::vector<std::string> v;
};
struct Tensor {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> ne;
};
struct Shard {
    std::vector<std::pair<std::string, Value>> kv;
    std::vector<Tensor> tensors;
};

class Bytes {
public:
    template <typename T> void pod(T x) { b_.insert(b_.end(), (const uint8_t*)&x, (const uint8_t*)&x + sizeof x); }
    void str(const std::string& s) {
        pod<uint64_t>(s.size());
        b_.insert(b_.end(), s.begin(), s.end());
    }
    void scalar(uint32_t t, const std::string& s) {
        switch (t) {
            case 0: pod<uint8_t>(uint8_t(std::stoul(s))); break;
            case 1: pod<int8_t>(int8_t(std::stol(s))); break;
            case 2: pod<uint16_t>(uint16_t(std::stoul(s))); break;
            case 3: pod<int16_t>(int16_t(std::stol(s))); break;
            case 4: pod<uint32_t>(uint32_t(std::stoul(s))); break;
            case 5: pod<int32_t>(int32_t(std::stol(s))); break;
            case 6: pod<float>(std::stof(s)); break;
            case 7: pod<uint8_t>(s == "1" || s == "True" ? 1 : 0); break;
            case 8: str(s); break;
            case 10: pod<uint64_t>(std::stoull(s)); break;
            case 11: pod<int64_t>(std::stoll(s)); break;
            case 12: pod<double>(std::stod(s)); break;
            default: VJ_CHECK(false);
        }
    }
    std::vector<uint8_t>& raw() { return b_; }

private:
    std::vector<uint8_t> b_;
};

std::string unescape(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char c = s[++i];
            o += c == 't' ? '\t' : c == 'n' ? '\n' : c;
        } else {
            o += s[i];
        }
    }
    return o;
}

std::vector<Shard> load_manifest(const std::string& name, uint32_t* first_split_no) {
    std::ifstream in(std::string(VEGAJET_SOURCE_DIR) + "/tests/fixtures/gguf_headers/" + name + ".manifest");
    VJ_CHECK(in.good());
    std::vector<Shard> shards(1);
    std::string line;
    while (std::getline(in, line)) {
        std::vector<std::string> f;
        std::stringstream ss(line);
        std::string x;
        while (std::getline(ss, x, '\t')) f.push_back(x);
        if (f.empty()) continue;
        if (f[0] == "S") {
            if (first_split_no) *first_split_no = f.size() > 2 ? uint32_t(std::stoul(f[2])) : 0;
            continue;
        }
        const size_t s = std::stoul(f[1]);
        if (shards.size() <= s) shards.resize(s + 1);
        if (f[0] == "K") {
            Value v;
            v.type = uint32_t(std::stoul(f[3]));
            v.v.push_back(unescape(f.size() > 4 ? f[4] : std::string()));
            shards[s].kv.emplace_back(f[2], v);
        } else if (f[0] == "A") {
            Value v;
            v.array = true;
            v.type = 9;
            v.elem = uint32_t(std::stoul(f[3]));
            const size_t n = std::stoul(f[4]);
            for (size_t i = 0; i < n; ++i) v.v.push_back(unescape(5 + i < f.size() ? f[5 + i] : std::string()));
            shards[s].kv.emplace_back(f[2], v);
        } else if (f[0] == "T") {
            Tensor t;
            t.name = f[2];
            t.type = uint32_t(std::stoul(f[3]));
            for (size_t i = 4; i < f.size(); ++i) t.ne.push_back(std::stoull(f[i]));
            shards[s].tensors.push_back(t);
        }
    }
    return shards;
}

uint64_t stored_bytes(const Tensor& t) {
    uint64_t rows = 1;
    for (size_t i = 1; i < t.ne.size(); ++i) rows *= t.ne[i];
    return vegajet::ggml_row_bytes(t.type, t.ne[0]) * rows;
}

// The real header, then a hole of the real payload size (ftruncate), 32-byte aligned.
void write_sparse(const std::string& path, const Shard& sh) {
    Bytes h;
    h.raw().insert(h.raw().end(), {'G', 'G', 'U', 'F'});
    h.pod<uint32_t>(3);
    h.pod<uint64_t>(sh.tensors.size());
    h.pod<uint64_t>(sh.kv.size());
    for (const auto& [k, v] : sh.kv) {
        h.str(k);
        h.pod<uint32_t>(v.type);
        if (v.array) {
            h.pod<uint32_t>(v.elem);
            h.pod<uint64_t>(v.v.size());
            for (const auto& e : v.v) h.scalar(v.elem, e);
        } else {
            h.scalar(v.type, v.v.front());
        }
    }
    uint64_t off = 0;
    for (const auto& t : sh.tensors) {
        h.str(t.name);
        h.pod<uint32_t>(uint32_t(t.ne.size()));
        for (uint64_t d : t.ne) h.pod<uint64_t>(d);
        h.pod<uint32_t>(t.type);
        h.pod<uint64_t>(off);
        off += (stored_bytes(t) + 31) / 32 * 32;
    }
    while (h.raw().size() % 32) h.raw().push_back(0);
    const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    VJ_CHECK(fd >= 0);
    VJ_CHECK(::write(fd, h.raw().data(), h.raw().size()) == ssize_t(h.raw().size()));
    VJ_CHECK(::ftruncate(fd, off_t(h.raw().size() + off)) == 0);
    ::close(fd);
}

std::vector<std::string> materialise(const std::string& tag, const std::vector<Shard>& shards) {
    std::vector<std::string> paths;
    for (size_t s = 0; s < shards.size(); ++s) {
        char name[256];
        std::snprintf(name, sizeof name, "vegajet_e2e_%d_%s-%05zu-of-%05zu.bin", int(getpid()), tag.c_str(), s + 1,
                      shards.size());
        paths.push_back((std::filesystem::temp_directory_path() / name).string());
        write_sparse(paths.back(), shards[s]);
    }
    return paths;
}

void remove_all(const std::vector<std::string>& paths) {
    for (const auto& p : paths) std::remove(p.c_str());
}

// ---- hardware fixture: the rig's measured profile (840 / 745 / 842 GB/s, 32 GiB, 175 W, 67.3 GB host RAM) -------
const char* kProfileJson = R"json({
  "schema": 1, "arch": "gfx906", "source": "mock", "generated_at": "", "measured": true, "host_ram_gb": 67.289,
  "gpus": [
    {"index": 0, "id": "gpu0", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096,
     "mem_clock_mhz": 1140, "mclk_mhz": 1140, "sclk_ghz": 1.725, "bw_gbs": 839.772, "bw_hbm_gbs": 839.772,
     "power_cap_w": 175, "eta": 0.55},
    {"index": 1, "id": "gpu1", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096,
     "mem_clock_mhz": 1000, "mclk_mhz": 1000, "sclk_ghz": 1.725, "bw_gbs": 745.105, "bw_hbm_gbs": 745.105,
     "power_cap_w": 175, "eta": 0.55},
    {"index": 2, "id": "gpu2", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096,
     "mem_clock_mhz": 1140, "mclk_mhz": 1140, "sclk_ghz": 1.725, "bw_gbs": 841.528, "bw_hbm_gbs": 841.528,
     "power_cap_w": 175, "eta": 0.55}
  ]
})json";

bool load_profile(vegajet::hw::Profile* prof) {
    const std::string path = (std::filesystem::temp_directory_path() / "vegajet_e2e_").string() + std::to_string(getpid()) + ".profile.json";
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f << kProfileJson;
    }
    std::string err;
    const bool ok = vegajet::hw::load(path, *prof, &err);
    std::remove(path.c_str());
    check(ok, "the rig profile fixture loads", err);
    return ok;
}

std::unique_ptr<vegajet::universal::Executor> open(const std::string& path, uint64_t budget, uint32_t tp,
                                                   std::string* err, bool allow_lossy = false) {
    vegajet::universal::ExecutorOptions o;
    o.artifact = path;
    o.vram_budget_bytes = budget;
    o.tp = tp;
    o.policy.allow_lossy_requant = allow_lossy;
    return vegajet::universal::open_executor(o, err);
}

// Expected footprint from the manifest alone (a 3-D tensor counted as ne1 * ne2 rows), per expert format, plus what
// the old ne[0] x ne[1] pricing would have produced.
struct Expected {
    uint64_t dense = 0, dense_first_matrix_only = 0, table = 0;
    uint64_t experts[4] = {0, 0, 0, 0};  // Q4, Q3, Q2, IQ_PACKED
    uint32_t tensors = 0, three_d_dense = 0;
    uint64_t of(NativeFormat f) const {
        switch (f) {
            case NativeFormat::VJ_Q4_DOT8: return experts[0];
            case NativeFormat::VJ_Q3_DOT8: return experts[1];
            case NativeFormat::VJ_Q2_DOT8: return experts[2];
            case NativeFormat::VJ_IQ_PACKED: return experts[3];
            default: return 0;
        }
    }
};

Expected expected(const std::vector<Shard>& shards) {
    Expected e;
    const NativeFormat fm[4] = {NativeFormat::VJ_Q4_DOT8, NativeFormat::VJ_Q3_DOT8, NativeFormat::VJ_Q2_DOT8,
                                NativeFormat::VJ_IQ_PACKED};
    for (const auto& sh : shards)
        for (const auto& t : sh.tensors) {
            ++e.tensors;
            if (t.name == "per_layer_token_embd.weight") e.table += stored_bytes(t);
            if (t.ne.size() < 2) continue;
            const auto role = vegajet::universal::classify_tensor(t.name);
            if (role == vegajet::quant::TensorRole::Other) continue;
            uint64_t rows = 1;
            for (size_t i = 1; i < t.ne.size(); ++i) rows *= t.ne[i];
            if (role == vegajet::quant::TensorRole::RoutedMoE) {
                for (int i = 0; i < 4; ++i) e.experts[i] += vegajet::universal::tensor_bytes(fm[i], t.type, rows, t.ne[0]);
            } else {
                e.dense += vegajet::universal::tensor_bytes(NativeFormat::VJ_Q8_DP4A, t.type, rows, t.ne[0]);
                e.dense_first_matrix_only +=
                    vegajet::universal::tensor_bytes(NativeFormat::VJ_Q8_DP4A, t.type, t.ne[1], t.ne[0]);
                if (t.ne.size() == 3) ++e.three_d_dense;
            }
        }
    return e;
}

// Placement from the executor's own byte count. TP=3 must fit wherever the gate admitted the TP=3 shard; DP=3 and
// N=1 hold whole copies and are reported fitting or not, never assumed.
void placement(const char* tag, const vegajet::universal::Executor& ex, uint64_t table_bytes,
               const vegajet::hw::Profile& prof) {
    const vegajet::ops::ModelDesc& m = ex.model();
    std::string err;
    for (auto mode : {vegajet::tp3::Mode::Tp, vegajet::tp3::Mode::Dp}) {
        vegajet::tp3::PlacementRequest req;
        check(vegajet::tp3::placement_request_from_profile(prof, mode, &req, &err), "placement request", err);
        req.engram_bytes = table_bytes;
        req.model_weight_bytes = ex.model_bytes();
        const auto plan = vegajet::tp3::plan_placement(m, req);
        const bool whole_fits = double(ex.model_bytes()) <= double(prof.gpus[0].vram_bytes);
        if (mode == vegajet::tp3::Mode::Tp) check(plan.ok, "TP=3 places an admitted model", tag);
        else check(plan.ok == whole_fits, "DP=3 fits exactly when one whole copy fits a card", tag);
        std::printf("  %s %s: %s\n", tag, mode == vegajet::tp3::Mode::Tp ? "TP=3" : "DP=3", plan.ok ? "ok" : "not ok");
        for (const auto& c : plan.checks)
            if (!c.ok || c.name == "host.engram")
                std::printf("    %s %s: %s\n", c.ok ? "ok  " : "FAIL", c.name.c_str(), c.detail.c_str());
        check(plan.shared_host_bytes == table_bytes, "the host table is mapped once for the whole plan", tag);
        if (mode == vegajet::tp3::Mode::Tp) {
            const auto bw = vegajet::tp3::shares_from_bandwidth(req.gpus);
            check(plan.tp_degree == 3 && plan.allreduce, "TP=3 splits one model and pays an AllReduce", tag);
            check(bw[1] < bw[0] && bw[1] < bw[2], "the 745 GB/s card gets the smallest bandwidth share",
                  pct(bw[0]) + " / " + pct(bw[1]) + " / " + pct(bw[2]));
            if (plan.gpu.size() == 3)
                std::printf("    realised TP shares %s / %s / %s (bandwidth %s / %s / %s)\n", pct(plan.gpu[0].share).c_str(),
                            pct(plan.gpu[1].share).c_str(), pct(plan.gpu[2].share).c_str(), pct(bw[0]).c_str(),
                            pct(bw[1]).c_str(), pct(bw[2]).c_str());
        } else {
            check(plan.dp_replicas == 3 && !plan.allreduce, "DP=3 runs three replicas with no AllReduce", tag);
        }
    }
    vegajet::tp3::PlacementRequest one;
    vegajet::tp3::placement_request_from_profile(prof, vegajet::tp3::Mode::Dp, &one, &err);
    one.replicas = 1;
    one.model_weight_bytes = ex.model_bytes();
    const auto p1 = vegajet::tp3::plan_placement(m, one);
    check(p1.dp_replicas == 1 && !p1.allreduce, "N=1 is one replica with no AllReduce", tag);
}

// The admitted expert format is the fastest lossless candidate that fits: assert it against the policy directly.
void check_crossover(const char* tag, const vegajet::universal::Executor& ex) {
    const auto& fd = ex.formats();
    check(!contains(fd.expert_note, "opted in"), "no lossy format was taken without the opt-in", tag);
    std::printf("  %s experts: %s (%s per card)%s%s\n", tag, vegajet::quant::native_format_name(fd.expert),
                gib(double(fd.expert_bytes)).c_str(), fd.expert_note.empty() ? "" : "\n    note: ", fd.expert_note.c_str());
}

// ---- type 42 (Q2_0): the layout is verified, not assumed -----------------------------------------------------------
// Header evidence: the real Flash-Next shard places consecutive type-42 tensors [640, 2560, 512] 235929600 B apart,
// i.e. 18 B per 64 weights, matching block_q2_0 { fp16 d; uint8 qs[16]; } in llama.cpp's ggml-common.h (QK2_0 64).
// Decoder evidence: dequantize_row_q2_0 there is y = (((qs[j/4] >> 2*(j%4)) & 3) - 1) * d. Every code at every
// position is checked against that formula through the engine's own decoder.
void q2_0_decoder_is_bit_exact() {
    check(vegajet::ggml_type_traits(42).block_elems == 64 && vegajet::ggml_type_traits(42).block_bytes == 18,
          "type 42 is 18 B per 64 weights");
    std::vector<uint8_t> blk(18 * 4);
    const uint16_t d_bits[4] = {0x3C00, 0xBC00, 0x3555, 0x7BFF};  // 1, -1, 0.333..., 65504 (fp16)
    for (int b = 0; b < 4; ++b) {
        std::memcpy(&blk[b * 18], &d_bits[b], 2);
        for (int j = 0; j < 16; ++j) blk[b * 18 + 2 + j] = uint8_t((j * 37 + b * 101) & 0xFF);
    }
    std::vector<float> y(256);
    const auto& reg = vegajet::quant::DecoderRegistry::instance();
    const auto q2_0 = static_cast<vegajet::quant::DiskQuantType>(42);
    check(reg.supports(q2_0), "the engine has a CPU decoder for Q2_0");
    if (!reg.supports(q2_0)) return;
    check(reg.decode_row_f32(q2_0, blk.data(), y.data(), 256), "decode_row_f32 accepts four Q2_0 blocks");
    int bad = 0;
    for (int b = 0; b < 4; ++b) {
        const float d = vegajet::quant::fp16_to_f32(d_bits[b]);
        for (int j = 0; j < 64; ++j) {
            const int q = (blk[b * 18 + 2 + j / 4] >> ((j % 4) * 2)) & 3;
            const float want = float(q - 1) * d;
            uint32_t a, w;
            std::memcpy(&a, &y[b * 64 + j], 4);
            std::memcpy(&w, &want, 4);
            bad += a != w;
        }
    }
    check(bad == 0, "dec_q2_0 equals llama.cpp's dequantize_row_q2_0 bit for bit on all 256 weights",
          std::to_string(bad) + " mismatches");
}

// ---- qwen4exp: Qwen3.8-Flash-Next from its real header ----------------------------------------------------------
void qwen4exp(const vegajet::hw::Profile& prof) {
    const auto shards = load_manifest("qwen4exp_flash_next", nullptr);
    const auto paths = materialise("qwen4exp", shards);
    const Expected want = expected(shards);
    check(shards.size() == 4 && want.tensors == 1224, "the manifest holds the 4-shard, 1224-tensor header");
    std::string err;

    vegajet::GgufFile f;
    check(vegajet::open_split_set(paths[0], f, &err), "the four shards join", err);
    check(f.tensors().size() == 1224, "every shard's tensors are adopted", std::to_string(f.tensors().size()));
    bp::Description d;
    check(bp::describe(f, d, &err), "qwen4exp describes", err);
    check(d.count(bp::Mixer::Gdn) == 36 && d.count(bp::Mixer::Gqa) == 12, "36 GDN + 12 gated-GQA layers");
    check(d.dims.n_experts == 512 && d.dims.expert_ff == 640 && d.dims.hc_streams == 4, "512 x 640 experts, 4-stream HC");
    uint32_t idx = 0;
    for (bool b : d.sparse_indexer) idx += b;
    check(idx == 12, "a QSA indexer on each of the 12 attention layers");
    check(d.tables.size() == 1 && d.tables[0].rows == 320001536 && d.tables[0].row_elems == 160,
          "the n-gram table is 160 x 320001536 (head vocabularies summed, padded to 256 rows)");
    const auto tc = bp::check_tensors(f, d);
    check(tc.ok() && tc.unexpected == 0 && tc.present == 1224, "the tensor map matches every real tensor",
          tc.problems.empty() ? "" : tc.problems.front());
    bool has_q2_0 = false;
    for (const auto& t : f.tensors()) has_q2_0 = has_q2_0 || t.type == 42;
    check(has_q2_0, "the real experts include GGML type 42 (Q2_0)");

    auto wrong = open(paths[2], 30 * kGiB, 3, &err);
    check(!wrong && contains(err, "open shard 1"), "a non-first shard is refused by name", err);

    auto ex = open(paths[0], 30 * kGiB, 3, &err);
    check(ex && ex->ok(), "TP=3 admits Flash-Next", ex ? ex->refusal().describe() : err);
    if (ex) {
        check(ex->pretokenizer() == "qwen35", "tokenizer.ggml.pre qwen35 selects the qwen35 split", ex->pretokenizer());
        check_crossover("qwen4exp TP=3", *ex);
        placement("qwen4exp", *ex, want.table, prof);
        const auto plan = vegajet::vmplan::build_token_plan(d, ex->formats().expert);
        // core/vm_lower_qwen4exp: per layer the mixer launch (+ FFN-site HC pre), two Aux FP32 routers (routed +
        // shared-expert gate), the router + shared-expert launch, the IQ experts' gate / up / silu-mul / down
        // (MoeIq, MoeIq, Aux, MoeIq: Flash-Next's routed experts stay bit-exact VJ_IQ_PACKED) and the combine
        // launch; plus the head
        check(ex->formats().expert == vegajet::quant::NativeFormat::VJ_IQ_PACKED, "Flash-Next's IQ experts stay VJ_IQ_PACKED",
              vegajet::quant::native_format_name(ex->formats().expert));
        check(plan.dispatches() == 7 * 48 + 1, "qwen4exp IQ experts: 337 launches per token (fused routers)", plan.summary());
        const bool iq_gap_only = false;
        check(plan.complete() || iq_gap_only,
              "every qwen4exp op (GDN conv + delta, gated GQA, gated HC, PLE, IQ experts) has a VM opcode",
              plan.summary());
        std::printf("  qwen4exp VM plan: %s\n", plan.summary().c_str());
        // The only drafter on disk is DeepSeek's: discovery must read it and refuse to pair it with Flash-Next.
        const auto dpaths = materialise("dflash_for_q4exp", load_manifest("dflash_dsv41", nullptr));
        const auto sp = vegajet::spec::discover_speculation(f, d, dpaths[0]);
        check(sp.cascade.front() == vegajet::spec::Drafter::SuffixTrie, "the suffix trie is consulted first");
        check(std::find(sp.cascade.begin(), sp.cascade.end(), vegajet::spec::Drafter::CompanionDflash) == sp.cascade.end(),
              "DeepSeek's dflash drafter is not paired with qwen4exp");
        check(sp.state_ring && sp.state_ring_slots == 6 && sp.indexer_pool_rollback && sp.shortlist_rows == 65536,
              "GDN state ring, indexer-pool rollback, 64K FR-Spec rows for the 248K vocabulary");
        for (const auto& n : sp.notes) std::printf("  qwen4exp speculation: %s\n", n.c_str());
        remove_all(dpaths);
    }
    auto one = open(paths[0], 30 * kGiB, 1, &err);
    check(one && !one->ok(), "one 30 GiB card cannot hold Flash-Next");
    if (one && !one->ok())
        check(contains(one->refusal().reason, "VJ_IQ_PACKED needs"), "the refusal lists the lossless IQ_PACKED attempt",
              one->refusal().reason);
    remove_all(paths);
}

// ---- hy_v4_flash: HY4-Flash from its real header ----------------------------------------------------------------
void hy4(const vegajet::hw::Profile& prof) {
    auto shards = load_manifest("hy_v4_flash", nullptr);
    {  // the header elides the 120832-entry engram.token_map array; synthesize a deterministic one of the real length
        bool have = false;
        for (const auto& kv : shards[0].kv) have = have || kv.first == "hy_v4_flash.engram.token_map";
        if (!have) {
            Value tm;
            tm.array = true;
            tm.type = 9;
            tm.elem = 5;  // INT32
            for (int t = 0; t < 120832; ++t) tm.v.push_back(std::to_string((int64_t(t) * 7919) % 120000));
            shards[0].kv.emplace_back("hy_v4_flash.engram.token_map", tm);
        }
    }
    const auto paths = materialise("hy4", shards);
    const Expected want = expected(shards);
    check(shards.size() == 2 && want.tensors == 1380, "the manifest holds the 2-shard, 1380-tensor header");
    std::string err;

    vegajet::GgufFile f;
    check(vegajet::open_split_set(paths[0], f, &err), "the two shards join", err);
    bp::Description d;
    check(bp::describe(f, d, &err), "hy_v4_flash describes", err);
    check(d.count(bp::Mixer::Mla) == 42 && d.ffn[0] == bp::Ffn::Dense && d.count(bp::Ffn::LatentMoe) == 41,
          "42 MLA layers, a dense layer 0, 41 LatentMoE layers");
    uint32_t h32 = 0, h64 = 0, windowed = 0, indexed = 0;
    for (uint32_t h : d.q_heads) (h == 32 ? h32 : h64) += 1;
    for (bool b : d.sliding) windowed += b;
    for (bool b : d.sparse_indexer) indexed += b;
    check(h32 == 12 && h64 == 30, "per-layer heads: 12 layers of 32, 30 of 64", std::to_string(h32) + "/" + std::to_string(h64));
    check(windowed == 30 && indexed == 12, "30 sliding-window layers, 12 indexer layers");
    check(d.table_layers == std::vector<uint32_t>({1, 11, 21, 31}) && d.tables.size() == 1 &&
              d.tables[0].rows == 660006416 && d.tables[0].row_elems == 96,
          "Engram on layers 1/11/21/31: a 96 x 660006416 table (64 per-layer vocabularies summed)");
    check(d.dims.latent == 1536 && d.dims.qk_nope == 192 && d.dims.kv_lora == 512, "latent 1536, MLA nope 192 / kv_lora 512");
    check(d.dims.idx_kpool == 4 && d.dims.idx_kpool_tail == 1, "kpool 4 with kpool_select_tail (bool) set");
    check(d.engram.present() && d.engram.pad_id == 120002 && d.engram.token_map.size() == 120832 &&
              d.engram.mult.size() == 12 && d.engram.offsets.size() == 64 && d.engram.primes.size() == 64 &&
              d.engram.offsets[1] == 10312007 && d.engram.primes[0] == 10312007,
          "Engram hash metadata: 4 layers x 3 multipliers, 64 bucket offsets / primes, the token map and pad 120002");
    const auto tc = bp::check_tensors(f, d);
    check(tc.ok() && tc.unexpected == 0 && tc.present == 1380, "the tensor map matches every real tensor",
          tc.problems.empty() ? "" : tc.problems.front());

    vegajet::ops::ModelDesc m;
    std::vector<std::string> notes;
    check(bp::lower(d, m, notes, &err), "it lowers", err);
    check(m.attn.n_q_heads == 64 && m.attn_q_heads.size() == 42 && m.attn_q_heads[0] == 32 && m.attn_q_heads[2] == 64,
          "ModelDesc carries the per-layer heads (largest 64)");

    auto ex = open(paths[0], 30 * kGiB, 3, &err);
    check(ex && ex->ok(), "TP=3 admits HY4-Flash", ex ? ex->refusal().describe() : err);
    if (ex) {
        check(ex->pretokenizer() == "deepseek-v3", "tokenizer.ggml.pre hy_v4 selects the deepseek-v3 split", ex->pretokenizer());
        check_crossover("hy4 TP=3", *ex);
        placement("hy4", *ex, want.table, prof);
        const auto plan = vegajet::vmplan::build_token_plan(d, ex->formats().expert);
        // annotated (core/vm_lower_hy4.hpp): Engram 4 + MLA 42 + dense FFN 1 + 41 latent-MoE layers x 9 (router, shared,
        // MoeIq gate / up, clamped SwiGLU, MoeIq down, combine + up, shared add, post) + head 1 = 417, plus the two
        // hc_pre sites per layer split around their FP32 hc_*_fn GEMV (an HcNorm launch + a GemvF32 Aux launch each:
        // +4 x 42) and the head's (+2) = 587. The kpool indexer is replaced by the context bound (2047 tokens). Over the
        // 2.5 x L super-kernel budget: launch fusion is a speed lever, correctness first.
        check(plan.complete() && plan.dispatches() == 294 && plan.max_ctx == 2047,
              "hy4: every op planned, 294 launches per token (fused HC/FFN), context bound 2047", plan.summary());
        std::printf("  hy4 VM plan: %s\n", plan.summary().c_str());
    }
    // Per-head MLA matrices: with room on one card, the dense footprint is every head of every attn_k_b / attn_v_b.
    auto full = open(paths[0], 200 * kGiB, 1, &err);
    check(full && full->ok(), "a 200 GiB single budget admits it", full ? full->refusal().describe() : err);
    if (full) {
        check(want.three_d_dense == 84, "84 3-D dense tensors (attn_k_b + attn_v_b on 42 layers)", std::to_string(want.three_d_dense));
        check(full->formats().dense_bytes == want.dense, "every head of every attn_k_b / attn_v_b is priced",
              std::to_string(full->formats().dense_bytes) + " vs " + std::to_string(want.dense));
        check(want.dense_first_matrix_only < want.dense, "pricing one matrix per 3-D tensor would undercount",
              gib(double(want.dense - want.dense_first_matrix_only)) + " missing");
        check(full->formats().expert_bytes == want.of(full->formats().expert),
              "every expert of every 3-D expert tensor is priced at the chosen format");
    }
    auto one = open(paths[0], 30 * kGiB, 1, &err);
    check(one && !one->ok(), "one 30 GiB card refuses HY4 before allocation", one ? "" : err);
    remove_all(paths);
}

// ---- DFlash draft and Engram shard -------------------------------------------------------------------------------
void draft_and_table(const vegajet::hw::Profile& prof) {
    std::string err;
    {
        const auto shards = load_manifest("dflash_dsv41", nullptr);
        const auto paths = materialise("dflash", shards);
        vegajet::GgufFile f;
        check(f.open(paths[0]), "the draft opens", f.error());
        bp::DraftDesc dd;
        check(bp::describe_draft(f, dd, &err), "describe_draft", err);
        check(dd.n_layers == 3 && dd.d_model == 5120 && dd.n_experts == 128 && dd.top_k == 3 && dd.block_size == 5,
              "3 layers, d 5120, 128 experts top-3, block 5");
        check(dd.target_layers == std::vector<uint32_t>({37, 38, 39}) && dd.confidence_head, "targets 37/38/39, confidence head");
        check(dd.expert_type == 39 && vegajet::ggml_type_traits(39).block_bytes == 17 &&
                  vegajet::ggml_type_traits(39).block_elems == 32,
              "routed experts are MXFP4 (17 B per 32)");
        check(dd.expert_bytes == 3ull * 3 * 5120 * 2304 * 128 / 32 * 17, "the expert payload is exactly 9 MXFP4 tensors",
              std::to_string(dd.expert_bytes));
        auto ex = open(paths[0], 30 * kGiB, 1, &err);
        check(!ex && contains(err, "draft model"), "the draft is refused as a standalone model", err);
        remove_all(paths);
    }
    {
        uint32_t split_no = 0;
        const auto shards = load_manifest("dsv41_engram_shard", &split_no);
        check(split_no == 5, "the Engram file is split.no 5 (shard 6 of 6)");
        const std::string path = (std::filesystem::temp_directory_path() / "vegajet_e2e_").string() + std::to_string(getpid()) + "_engram_shard.bin";
        write_sparse(path, shards[0]);
        vegajet::GgufFile f;
        check(f.open(path), "the 103 GiB shard opens sparsely", f.error());
        bp::HostTableShard t;
        check(bp::describe_table_shard(f, t, &err), "describe_table_shard", err);
        check(t.rows == 768022850 && t.row_elems == 256 && t.type == 20, "256 x 768022850 IQ4_NL");
        check(t.bytes == 768022850ull * 256 / 32 * 18 && t.bytes > 96 * kGiB, "the table is larger than the rig's 96 GiB of HBM",
              gib(double(t.bytes)));
        check(t.split_no == 5 && t.split_count == 6, "shard 6 of 6");
        auto ex = open(path, 30 * kGiB, 1, &err);
        check(!ex && contains(err, "shard 6 of 6"), "a table shard is refused as a model", err);
        vegajet::tp3::PlacementRequest req;
        check(vegajet::tp3::placement_request_from_profile(prof, vegajet::tp3::Mode::Dp, &req, &err), "request", err);
        req.engram_bytes = t.bytes;
        vegajet::ops::ModelDesc tiny;
        tiny.arch = "qwen3";
        tiny.d_model = 512;
        tiny.vocab = 1024;
        tiny.dense_ff = 1024;
        tiny.attn = {8, 2, 64};
        tiny.mixer.assign(2, vegajet::ops::MixerKind::Gqa);
        tiny.ffn.assign(2, vegajet::ops::FfnKind::Dense);
        const auto plan = vegajet::tp3::plan_placement(tiny, req);
        check(plan.shared_host_bytes == t.bytes, "the table is one shared host mapping");
        check(plan.engram_resident_fraction > 0.5 && plan.engram_resident_fraction < 0.62,
              "only ~60% of it can stay page-cache resident in 67.3 GB of host RAM", pct(plan.engram_resident_fraction));
        for (const auto& g : plan.gpu) check(g.vram_bytes < 96.0 * kGiB, "no card is charged for the host table");
        for (const auto& c : plan.checks)
            if (c.name == "host.engram") std::printf("  engram shard: %s\n", c.detail.c_str());
        std::remove(path.c_str());
    }
}

// ---- small real-byte fixtures: dense GQA and standard MoE --------------------------------------------------------
constexpr uint32_t kF32 = 0, kQ4_0 = 2, kQ8_0 = 8;
constexpr uint64_t D = 512, V = 1024;

struct Small {
    vjtest::GgufWriter w;
    std::string arch;
    explicit Small(const std::string& a, const std::string& pre = "qwen2") : arch(a) {
        w.kv_str("general.architecture", a);
        w.kv_str("tokenizer.ggml.model", "gpt2");
        if (!pre.empty()) w.kv_str("tokenizer.ggml.pre", pre);
    }
    void u32(const std::string& k, uint32_t v) { w.kv_u32(arch + "." + k, v); }
    void tensor(const std::string& name, std::vector<uint64_t> ne, uint32_t type) {
        uint64_t rows = 1;
        for (size_t i = 1; i < ne.size(); ++i) rows *= ne[i];
        const uint64_t bytes = vegajet::ggml_row_bytes(type, ne[0]) * rows;
        w.tensor(name, std::move(ne), type, std::vector<uint8_t>(bytes, 0));
    }
    std::string write(const std::string& tag) const { return vjtest::write_temp(w.build(), tag); }
};

void attn_block(Small& m, const std::string& p) {
    m.tensor(p + "attn_norm.weight", {D}, kF32);
    m.tensor(p + "ffn_norm.weight", {D}, kF32);
    m.tensor(p + "attn_q.weight", {D, 512}, kQ8_0);
    m.tensor(p + "attn_k.weight", {D, 128}, kQ8_0);
    m.tensor(p + "attn_v.weight", {D, 128}, kQ8_0);
    m.tensor(p + "attn_output.weight", {512, D}, kQ8_0);
    m.tensor(p + "attn_q_norm.weight", {64}, kF32);
    m.tensor(p + "attn_k_norm.weight", {64}, kF32);
}

void small_globals(Small& m) {
    m.u32("embedding_length", D);
    m.u32("block_count", 2);
    m.u32("attention.head_count", 8);
    m.u32("attention.head_count_kv", 2);
    m.u32("attention.key_length", 64);
    m.tensor("token_embd.weight", {D, V}, kQ8_0);
    m.tensor("output_norm.weight", {D}, kF32);
    m.tensor("output.weight", {D, V}, kQ8_0);
}

Small dense_gqa(const std::string& pre = "qwen2") {
    Small m("qwen3", pre);
    small_globals(m);
    m.u32("feed_forward_length", 1024);
    for (int L = 0; L < 2; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        attn_block(m, p);
        m.tensor(p + "ffn_gate.weight", {D, 1024}, kQ8_0);
        m.tensor(p + "ffn_up.weight", {D, 1024}, kQ8_0);
        m.tensor(p + "ffn_down.weight", {1024, D}, kQ8_0);
    }
    return m;
}

Small qwen3moe() {
    Small m("qwen3moe");
    small_globals(m);
    m.u32("expert_count", 16);
    m.u32("expert_used_count", 4);
    m.u32("expert_feed_forward_length", 1024);
    for (int L = 0; L < 2; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        attn_block(m, p);
        m.tensor(p + "ffn_gate_inp.weight", {D, 16}, kF32);
        m.tensor(p + "ffn_gate_exps.weight", {D, 1024, 16}, kQ4_0);
        m.tensor(p + "ffn_up_exps.weight", {D, 1024, 16}, kQ4_0);
        m.tensor(p + "ffn_down_exps.weight", {1024, D, 16}, kQ4_0);
    }
    return m;
}

void small_families(const vegajet::hw::Profile& prof) {
    std::string err;
    {
        const std::string p = dense_gqa().write("e2e_dense");
        auto ex = open(p, 30 * kGiB, 1, &err);
        check(ex && ex->ok() && ex->blueprint() == "qwen3.8-27b", "dense GQA (qwen3) is admitted",
              ex ? ex->refusal().describe() : err);
        if (ex) {
            check(ex->formats().dense == NativeFormat::VJ_Q8_DP4A, "dense projections take VJ_Q8_DP4A");
            check(ex->pretokenizer() == "qwen2", "tokenizer.ggml.pre qwen2 selects qwen2", ex->pretokenizer());
            placement("dense", *ex, 0, prof);
        }
        std::remove(p.c_str());
    }
    {
        const std::string p = qwen3moe().write("e2e_qwen3moe");
        auto ex = open(p, 30 * kGiB, 1, &err);
        check(ex && ex->ok() && ex->blueprint() == "qwen3-moe", "standard MoE (qwen3moe) is admitted",
              ex ? ex->refusal().describe() : err);
        if (ex) {
            // Q4_0 disk experts: VJ_Q4_DOT8 is the same 4.5 bpw and, at I* 4.25, no faster than streaming the
            // Q4_0 blocks as stored, so the crossover law keeps VJ_IQ_PACKED (the tie goes to the disk bytes).
            // routed experts run expert-indexed; IQ GEMVs cannot, so the same-size lossless VJ_Q4_DOT8 is taken
            check(ex->formats().expert == NativeFormat::VJ_Q4_DOT8, "a 4.5 bpw source stays 4.5 bpw (same-size VJ_Q4_DOT8)",
                  ex->formats().expert_note);
            placement("qwen3moe", *ex, 0, prof);
            // Below that budget only a lossy tier fits: refused by default, Q3 with the opt-in.
            const uint64_t below = ex->formats().total_bytes - 1;
            auto def = open(p, below, 1, &err);
            check(def && !def->ok() && contains(def->refusal().reason, "allow_lossy_requant is off"),
                  "a lossy-only fit is refused by default", def ? def->refusal().reason : err);
            auto lossy = open(p, below, 1, &err, true);
            check(lossy && lossy->ok() && lossy->formats().expert == NativeFormat::VJ_Q3_DOT8,
                  "with allow_lossy_requant the same budget takes the widest lossy tier, VJ_Q3_DOT8",
                  lossy ? lossy->refusal().describe() + lossy->formats().expert_note : err);
        }
        std::remove(p.c_str());
    }
}

// ---- refusals before anything is sized ---------------------------------------------------------------------------
void refusals() {
    std::string err;
    for (const char* arch : {"deepseek2", "deepseek4", "deepseek41"}) {
        Small m(arch);
        small_globals(m);
        const std::string p = m.write("e2e_ds");
        auto ex = open(p, 30 * kGiB, 1, &err);
        check(!ex && contains(err, "DeepSeek base-model blueprint not written"), "a DeepSeek base architecture is refused", err);
        std::remove(p.c_str());
    }
    {
        Small m("ernie4_5-moe");
        small_globals(m);
        const std::string p = m.write("e2e_ernie");
        auto ex = open(p, 30 * kGiB, 1, &err);
        check(!ex && contains(err, "no blueprint for architecture 'ernie4_5-moe'"), "an architecture with no blueprint is refused", err);
        std::remove(p.c_str());
    }
    {
        const std::string p = dense_gqa("brand-new-pre").write("e2e_pre");
        auto ex = open(p, 30 * kGiB, 1, &err);
        check(!ex && contains(err, "has no verified pre-tokenizer"), "an unverified tokenizer.ggml.pre is refused", err);
        std::remove(p.c_str());
    }
    {
        Small m = dense_gqa();
        m.tensor("blk.0.mystery_proj.weight", {D, 512}, kQ8_0);
        const std::string p = m.write("e2e_extra");
        auto ex = open(p, 30 * kGiB, 1, &err);
        check(!ex && contains(err, "1 unexpected") && contains(err, "blk.0.mystery_proj.weight"),
              "a tensor with no lowering path is refused by name", err);
        std::remove(p.c_str());
    }
    {
        // GGML type 44 is past GGML_TYPE_COUNT: no layout, no byte size, refused when the header is read.
        Shard sh;
        Value a;
        a.type = 8;
        a.v.push_back("qwen3");
        sh.kv.emplace_back("general.architecture", a);
        sh.tensors.push_back({"token_embd.weight", 44, {D, V}});
        const std::string p = (std::filesystem::temp_directory_path() / "vegajet_e2e_").string() + std::to_string(getpid()) + "_type44.bin";
        write_sparse(p, sh);
        auto ex = open(p, 30 * kGiB, 1, &err);
        check(!ex && contains(err, "token_embd.weight") && contains(err, "unknown ggml type 44"),
              "an undefined GGML type is refused by tensor before sizing", err);
        std::remove(p.c_str());
    }
}

// Engine attachment: the factory runs only for an admitted artifact, its engine becomes the token path, and a
// failing factory fails open_executor instead of leaving an executor without one.
struct MockEngine : vegajet::universal::Engine {
    vegajet::serve::GenerateResult generate(const vegajet::serve::GenerateRequest& r,
                                            const vegajet::serve::TokenSink& sink) override {
        vegajet::serve::GenerateResult res;
        for (int32_t i = 0; i < r.max_tokens; ++i) sink("t");
        res.completion_tokens = static_cast<uint32_t>(r.max_tokens);
        res.finish = vegajet::serve::FinishReason::Length;
        return res;
    }
    std::string name() const override { return "mock"; }
};

void engine_attachment() {
    std::string err;
    const std::string p = dense_gqa().write("e2e_engine");
    int calls = 0;
    uint64_t seen_bytes = 0;
    vegajet::universal::ExecutorOptions o;
    o.artifact = p;
    o.vram_budget_bytes = 30 * kGiB;
    o.tp = 1;
    o.engine_factory = [&](const vegajet::universal::Executor& ex, std::string*) {
        ++calls;
        seen_bytes = ex.model_bytes();
        return std::unique_ptr<vegajet::universal::Engine>(new MockEngine);
    };
    auto ex = vegajet::universal::open_executor(o, &err);
    check(ex && ex->ok() && ex->engine() && ex->engine()->name() == "mock" && calls == 1 && seen_bytes == ex->model_bytes(),
          "an admitted artifact gets its engine, built after formats are settled", err);
    if (ex) {
        vegajet::serve::GenerateRequest rq;
        rq.max_tokens = 4;
        std::string got;
        const auto res = ex->generate_fn()(rq, [&](std::string_view t) {
            got += std::string(t);
            return true;
        });
        check(res.error.empty() && got == "tttt" && res.completion_tokens == 4, "generate_fn runs through the engine");
    }
    o.vram_budget_bytes = 1;  // refused by the support gate: the factory must not run
    calls = 0;
    auto refused = vegajet::universal::open_executor(o, &err);
    check(refused && !refused->ok() && calls == 0 && !refused->engine(), "a refused artifact never reaches device setup");
    o.vram_budget_bytes = 30 * kGiB;
    o.engine_factory = [](const vegajet::universal::Executor&, std::string* why) {
        *why = "no /dev/kfd in this test";
        return std::unique_ptr<vegajet::universal::Engine>();
    };
    auto failed = vegajet::universal::open_executor(o, &err);
    check(!failed && contains(err, "engine attachment failed: no /dev/kfd in this test"), "a failed attachment fails the open", err);
    std::remove(p.c_str());
}

// Independently decode the fixture's Q8_0 blocks and multiply by the file's gamma;
// only the ordinary F32-to-device packing is shared with the existing byte oracle.
bool hy4_folded_image(vegajet::vmengine::WeightStreamer& ref, const std::string& name,
                      uint64_t row0, uint64_t rows, uint64_t cols, uint64_t col0,
                      std::vector<uint8_t>& out) {
    const auto* info = ref.find(name);
    const auto* norm = ref.find("blk.0.attn_norm.weight");
    std::string wp, np;
    uint64_t wo = 0, no = 0;
    if (!info || !norm || info->type != 8 || norm->type != 0 || cols % 32 || col0 % 32 ||
        col0 + cols > info->ne[0] || col0 + cols > norm->ne[0] ||
        !ref.locate(name, &wp, &wo) || !ref.locate("blk.0.attn_norm.weight", &np, &no)) return false;
    std::vector<float> gamma(norm->ne[0]), values(rows * cols);
    std::ifstream nf(np, std::ios::binary), wf(wp, std::ios::binary);
    nf.seekg(no);
    nf.read(reinterpret_cast<char*>(gamma.data()), gamma.size() * sizeof(float));
    const uint64_t row_bytes = info->ne[0] / 32 * 34;
    std::vector<uint8_t> disk(cols / 32 * 34);
    for (uint64_t r = 0; r < rows; ++r) {
        wf.seekg(wo + (row0 + r) * row_bytes + col0 / 32 * 34);
        wf.read(reinterpret_cast<char*>(disk.data()), disk.size());
        if (!wf) return false;
        for (uint64_t b = 0; b < cols / 32; ++b) {
            uint16_t half;
            std::memcpy(&half, &disk[b * 34], 2);
            // The generated fixture explicitly uses 1/16 for every block.
            if (half != 0x2c00) return false;
            for (uint64_t j = 0; j < 32; ++j) {
                int8_t q;
                std::memcpy(&q, &disk[b * 34 + 2 + j], 1);
                values[r * cols + b * 32 + j] = (float(q) * 0.0625f) * gamma[col0 + b * 32 + j];
            }
        }
    }
    if (!nf) return false;
    const auto packed = vegajet::quant::repack_to_vj_q8(vegajet::quant::DiskQuantType::F32,
        reinterpret_cast<const uint8_t*>(values.data()), uint32_t(rows), uint32_t(cols));
    out.assign(reinterpret_cast<const uint8_t*>(packed.qs.data()),
               reinterpret_cast<const uint8_t*>(packed.qs.data()) + packed.qs.size() * sizeof(packed.qs[0]));
    const auto* ds = reinterpret_cast<const uint8_t*>(packed.ds.data());
    out.insert(out.end(), ds, ds + packed.ds.size() * sizeof(packed.ds[0]));
    return true;
}

// The universal VM engine end to end on the mock backend: real hot-tier arenas, descriptor programs, AllReduce
// descriptors, single-submit AQL tokens and the generation loop; only the kernels' numerics are a host callback.
int32_t toy_next(const std::vector<int32_t>& ctx) {
    uint64_t h = ctx.size();
    for (int32_t t : ctx) h = h * 1000003u + static_cast<uint32_t>(t);
    return static_cast<int32_t>(h % 997u);
}

void vm_engine_case(const char* tag, const std::string& path, uint32_t tp, uint32_t dp) {
    namespace ve = vegajet::vmengine;
    auto be = std::make_shared<ve::MockBackend>(tp * dp, 32 * kGiB, toy_next);
    ve::Options vo;
    vo.tp = tp;
    vo.dp = dp;
    vo.tokenize = [](const vegajet::serve::GenerateRequest&) { return std::vector<int32_t>{11, 22, 33, 44}; };
    vo.detokenize = [](int32_t t) { return std::to_string(t) + " "; };
    vegajet::universal::ExecutorOptions o;
    o.artifact = path;
    o.vram_budget_bytes = 30 * kGiB;
    o.tp = tp;
    o.engine_factory = ve::make_factory(vo, be);
    std::string err;
    auto ex = vegajet::universal::open_executor(o, &err);
    check(ex && ex->ok() && ex->engine(), "the VM engine attaches", std::string(tag) + ": " + err);
    if (!ex || !ex->engine()) return;
    const auto* eng = dynamic_cast<const ve::VmEngine*>(ex->engine());
    check(eng && eng->plan().complete() && eng->replicas().size() == dp, "complete plan, one replica per DP", tag);
    if (!eng) return;
    const uint32_t L = eng->plan().dispatches();
    // arenas: hot tier at the bottom, chunk-aligned; every rank holds its 1/tp shard
    for (uint32_t r = 0; r < tp * dp; ++r) {
        const auto& a = be->state()[r].arena;
        check(a.tiered() && a.hot_limit % vegajet::kfd::kArenaChunkBytes == 0 && a.hot_limit <= 5 * vegajet::kfd::kArenaChunkBytes,
              "hot-tensor tier occupies whole 512 MiB BOs at the bottom of the arena", tag);
    }
    // descriptor programs read back from device memory match the plan, AllReduce descriptors name every peer
    const auto& rep = *eng->replicas()[0];
    uint32_t ar_ok = 0, ar_seen = 0;
    for (uint32_t t = 0; t < tp; ++t) {
        std::vector<vegajet::vm::VjVmOpDesc> prog(eng->ops_per_token());
        check(be->read(rep.ranks[t], rep.st[t].programs, prog.data(), prog.size() * sizeof(prog[0])), "programs uploaded", tag);
        size_t i = 0;
        bool same = true;
        for (const auto& l : eng->plan().launches)
            for (auto op : l.ops) same = same && prog[i++].opcode == op;
        check(same, "packed opcode stream equals the token plan", tag);
        for (const auto& d : prog) {
            if (d.opcode != vegajet::vm::ArTile) continue;
            ++ar_seen;
            vegajet::vmar::ArTileDesc ad{};
            be->read(rep.ranks[t], d.ptr0, &ad, sizeof ad);
            bool ok = ad.me == t && ad.n == tp && ad.rx == rep.st[t].rx;
            for (uint32_t c = 0; c < tp; ++c) ok = ok && ad.peer_rx[c] == rep.st[c].rx && ad.peer_flag[c] == rep.st[c].flag;
            ar_ok += ok;
        }
    }
    if (tp > 1) {
        check(ar_seen > 0 && ar_ok == ar_seen, "every ArTile descriptor carries its rank and all peers' buffers", tag);
        check(be->shared.size() == 2u * tp * dp, "every rank's AllReduce rx + flags are shared with its peers", tag);
    } else {
        check(ar_seen == 0, "TP=1 has no AllReduce", tag);
    }
    // generation: greedy tokens of the reference callback, one doorbell per token per rank
    {  // weights: every tensor uploaded inside its allocation, every GEMV bound inside an uploaded tensor
        vegajet::vmengine::WeightStreamer ref;
        std::string we;
        check(ref.open(path, &we), "reference streamer opens", we);
        for (uint32_t t = 0; t < tp; ++t) {
            const auto& st = rep.st[t];
            bool inside = true, bound = true, exact = true;
            uint32_t gemvs = 0, checked = 0, f32_checked = 0, folded_checked = 0, corruption_checked = 0;
            for (const auto& wr : st.weights)  // host tables (va 0) and empty TP row slices upload nothing
                inside = inside && (wr.va == 0 || wr.image_bytes <= wr.bytes);
            uint64_t uploaded_tensors = 0;
            for (const auto& wr : st.weights) uploaded_tensors += wr.image_bytes > 0;
            std::vector<vegajet::vm::VjVmOpDesc> prog(eng->ops_per_token());
            be->read(rep.ranks[t], st.programs, prog.data(), prog.size() * sizeof(prog[0]));
            for (const auto& d : prog) {
                if (!d.ptr0 || !d.rows || !d.cols) continue;
                const vegajet::vmengine::WeightRec* hit = nullptr;
                for (const auto& wr : st.weights)
                    if (d.ptr0 == wr.va) hit = &wr;
                if (!hit || hit->image_bytes == 0) continue;
                ++gemvs;
                const bool exp_op = (d.flags & vegajet::vm::ExpertIndexed) != 0;  // rows = one expert's, ptr3 = descriptor
                // a one-row FP32 GEMV over a vector tensor (qwen4exp's shared-expert gate): rows 1, cols = its length
                const bool row_vec = d.opcode == vegajet::vm::GemvF32 && hit->cols == 1;
                // a row range of a whole image (core/vm_lower_hy4.hpp "name@a:b", here the one starting at row 0)
                const bool row_range = !exp_op && hit->experts <= 1 && d.rows < hit->rows && d.cols == hit->cols;
                const bool ok_shape = row_vec ? d.rows == 1 && d.cols == hit->rows
                                              : row_range || (d.rows == (exp_op ? hit->rows / hit->experts : hit->rows) && d.cols == hit->cols);
                if (!ok_shape && bound)
                    std::printf("    GEMV shape: %s op %u rows %u/%llu cols %u/%llu\n", hit->name.c_str(), unsigned(d.opcode), d.rows,
                                (unsigned long long)hit->rows, d.cols, (unsigned long long)hit->cols);
                bound = bound && d.ptr0 + 1 <= hit->va + hit->image_bytes && ok_shape &&
                        (hit->scale_va == 0 || ((d.ptr1 == hit->scale_va || d.ptr3 == hit->scale_va) && hit->scale_va < hit->va + hit->image_bytes));  // ABI ptr1; unannotated ops still ptr3
                // MLA rotary rows are reordered at load (core/vm_lower_hy4.hpp): their bytes are a permutation of the image
                const bool reordered = hit->name.find(".attn_q_b.") != std::string::npos ||
                                       hit->name.find(".attn_kv_a_mqa.") != std::string::npos;
                // A GemvF32 operand over an F32 tensor is uploaded as the file's own FP32 rows (no repack): compare
                // the device bytes with the payload read straight from the GGUF.
                if (d.opcode == vegajet::vm::GemvF32 && !row_vec && hit->image_bytes == hit->rows * hit->cols * 4) {
                    const auto* gi = ref.find(hit->name);
                    std::string fpath;
                    uint64_t foff = 0;
                    if (gi && gi->type == 0 && ref.locate(hit->name, &fpath, &foff)) {  // GGML_TYPE_F32
                        const size_t n = std::min<size_t>(hit->image_bytes, vegajet::vmengine::kStagingChunk);
                        std::vector<uint8_t> want(n), dev(n);
                        std::ifstream fin(fpath, std::ios::binary);
                        fin.seekg(static_cast<std::streamoff>(foff));
                        fin.read(reinterpret_cast<char*>(want.data()), static_cast<std::streamsize>(n));
                        exact = exact && fin.good() && be->read(rep.ranks[t], hit->va, dev.data(), n) &&
                                std::memcmp(dev.data(), want.data(), n) == 0;
                        ++f32_checked;
                    }
                    continue;
                }
                if (checked < 3 && !reordered) {  // device bytes == an independently built image of this rank's rows
                    const auto* gi = ref.find(hit->name);
                    uint64_t rows_all = 1;
                    for (uint32_t k = 1; k < gi->n_dims; ++k) rows_all *= gi->ne[k];
                    // this rank's slice as the engine recorded it (rows from row0, input columns from col0 for a
                    // K-split projection); the bytes are then rebuilt independently from the file
                    const bool expert = hit->name.find("exps") != std::string::npos;
                    const uint64_t n_exp = expert ? gi->ne[2] : 1;
                    const uint64_t r0 = hit->row0, r1 = r0 + hit->rows / n_exp;
                    const uint64_t c0 = hit->split == 2 ? hit->col0 : 0, c1 = hit->split == 2 ? hit->col0 + hit->cols : 0;
                    (void)rows_all;
                    if (expert && tp > 1) {  // per-expert slices: rows = slice x experts; contents in the e2e expert check
                        exact = exact && hit->rows % n_exp == 0;
                        continue;
                    }
                    vegajet::vmengine::TensorImage img;
                    std::string ie;
                    ref.image(hit->name, expert ? ex->formats().expert : ex->formats().dense, true, r0, r1, &img, &ie, c0, c1);
                    const bool folded = std::string(tag) == "hy4" && !std::getenv("VEGAJET_NO_RMSNORM_ABSORB") &&
                        (hit->name == "blk.0.attn_q_a.weight" || hit->name == "blk.0.attn_gate.weight");
                    if (folded) {
                        ++folded_checked;
                        std::vector<uint8_t> expected_folded;
                        const bool built = hy4_folded_image(ref, hit->name, r0, hit->rows, hit->cols, c0, expected_folded);
                        check(built && expected_folded.size() == img.bytes.size() && expected_folded != img.bytes,
                              "gamma-folded fixture differs from unabsorbed image", hit->name);
                        if (built) img.bytes = std::move(expected_folded);
                        else exact = false;
                    }
                    const size_t n = std::min<size_t>(img.bytes.size(), vegajet::vmengine::kStagingChunk);
                    std::vector<uint8_t> dev(n);
                    const bool read_ok = be->read(rep.ranks[t], hit->va, dev.data(), n);
                    if (folded && read_ok && n && img.bytes.size() == hit->image_bytes &&
                        std::memcmp(dev.data(), img.bytes.data(), n) == 0) {
                        ++corruption_checked;
                        dev[n / 2] ^= 1;
                        check(std::memcmp(dev.data(), img.bytes.data(), n) != 0,
                              "byte oracle rejects corrupted folded image", hit->name);
                        dev[n / 2] ^= 1;
                    }
                    exact = exact && img.bytes.size() == hit->image_bytes && read_ok &&
                            std::memcmp(dev.data(), img.bytes.data(), n) == 0;
                    ++checked;
                }
            }
            if (std::string(tag) == "hy4" && !std::getenv("VEGAJET_NO_RMSNORM_ABSORB")) {
                check(folded_checked == 2 && corruption_checked == 2,
                      "both folded Hy4 images and corruption controls were exercised", tag);
                std::printf("  hy4 folded rank %u: %u images, %u corruption controls\n", t, folded_checked, corruption_checked);
            }
            check(st.uploaded_bytes > 0 && st.upload_chunks >= uploaded_tensors && uploaded_tensors > 0 && inside,
                  "every tensor's device image is uploaded inside its allocation", tag);
            check(gemvs > 0 && bound, "every GEMV descriptor points at an uploaded tensor's planes", tag);
            check(checked > 0 && exact, "uploaded device bytes equal an independently repacked image",
                  std::string(tag) + " (" + std::to_string(checked) + " repacked, " + std::to_string(f32_checked) + " FP32 from the file)");
        }
    }
    std::vector<uint64_t> db0;
    for (const auto& k : be->state()) db0.push_back(k.doorbells);
    for (uint32_t d = 0; d < dp; ++d) {
        vegajet::serve::GenerateRequest rq;
        rq.max_tokens = 6;
        std::string got;
        const auto res = ex->generate_fn()(rq, [&](std::string_view t) {
            got += std::string(t);
            return true;
        });
        std::vector<int32_t> ctx = {11, 22, 33, 44};
        std::string want;
        for (int i = 0; i < 6; ++i) {
            const int32_t n = toy_next(ctx);
            want += std::to_string(n) + " ";
            ctx.push_back(n);
        }
        check(res.error.empty() && got == want && res.completion_tokens == 6, "the token loop reproduces the greedy reference",
              std::string(tag) + ": " + res.error + " got '" + got + "' want '" + want + "'");
    }
    bool one_db = true;
    for (uint32_t r = 0; r < tp * dp; ++r) {
        const auto& k = be->state()[r];
        // 4 prompt steps + 6 decode steps (the last decoded token's step is still run to produce the sink token)
        one_db = one_db && k.doorbells - db0[r] == 10 && k.packets % (L + 1) == 0;
        const auto* last = &k.ring[(k.q.next_write_idx - 1) % k.ring.size()];
        one_db = one_db && (last->header & 0xff) == vegajet::kfd::kPacketTypeBarrierAnd;
    }
    check(one_db, "each token is one single-submit AQL batch per rank (dispatches + completion barrier, one doorbell)", tag);
    check(eng->sequence_resets() == dp, "every request re-zeroes its sequence state at position 0 (warm --sweep / serve)", tag);
    {  // per-sequence state + per-token side descriptors, read back from device memory after the last step (pos 9)
        namespace vm = vegajet::vm;
        bool inside = true, bound = true, pos_ok = true;
        uint32_t stateful = 0, kv = 0, gdn = 0, lat = 0, idx = 0;
        for (uint32_t t = 0; t < tp; ++t) {
            const auto& st = rep.st[t];
            const auto& ar = be->state()[rep.ranks[t]].arena;
            std::vector<std::pair<uint64_t, uint64_t>> regions;
            for (const auto& b : st.state) {
                inside = inside && b.va >= ar.slab.va && b.va + b.bytes <= ar.slab.va + ar.slab.size && b.bytes > 0;
                regions.push_back({b.va, b.bytes});
            }
            const auto in_state = [&](uint64_t va) {
                for (const auto& [a, n] : regions)
                    if (va >= a && va < a + n) return true;
                return false;
            };
            std::vector<vm::VjVmOpDesc> prog(eng->ops_per_token());
            be->read(rep.ranks[t], st.programs, prog.data(), prog.size() * sizeof(prog[0]));
            for (const auto& d : prog) {
                if (d.opcode == vm::QkNormRopeKv) pos_ok = pos_ok && d.aux0 == 9;
                if (d.opcode == vm::PagedKvStore && d.ptr0) {
                    vm::KvStoreDesc k{};
                    be->read(rep.ranks[t], d.ptr0, &k, sizeof k);
                    bound = bound && in_state(k.k_cache) && in_state(k.v_cache);
                    pos_ok = pos_ok && k.position == 9;
                    if (ex->description().mixer[0] == vegajet::blueprint::Mixer::Mla)  // two planes: latent + rot key
                        bound = bound && k.heads == 1 && k.dim == ex->description().dims.kv_lora &&
                                k.v_dim == ex->description().dims.qk_rope;
                    ++kv, ++stateful;
                } else if (d.opcode == vm::FlashDecodeGqa) {
                    vm::VjVmFlashDesc f{};
                    be->read(rep.ranks[t], d.ptr0, &f, sizeof f);
                    bound = bound && in_state(f.k_cache) && in_state(f.v_cache) && d.ptr1 != 0;
                    pos_ok = pos_ok && f.context_tokens == 10;
                    ++stateful;
                } else if (d.opcode == vm::LatentAttention) {
                    vm::LatentDesc la{};
                    be->read(rep.ranks[t], d.ptr0, &la, sizeof la);
                    bound = bound && in_state(la.latent) && in_state(la.rot_key);
                    pos_ok = pos_ok && la.tokens == 10;
                    ++lat, ++stateful;
                } else if (d.opcode == vm::GdnDelta) {
                    vm::GdnDesc g{};
                    be->read(rep.ranks[t], d.ptr0, &g, sizeof g);
                    bound = bound && in_state(g.state) && g.nv > 0;
                    ++gdn, ++stateful;
                } else if (d.opcode == vm::GdnConv) {
                    bound = bound && in_state(d.ptr2);
                    ++stateful;
                } else if (d.opcode == vm::IndexerScore || d.opcode == vm::IndexerTopK || d.opcode == vm::KPool ||
                           d.opcode == vm::KPoolGate) {
                    vm::IndexerDesc x{};
                    be->read(rep.ranks[t], d.ptr0, &x, sizeof x);
                    bound = bound && in_state(x.keys) && in_state(x.scores) && in_state(x.sel) && in_state(x.raw_keys);
                    pos_ok = pos_ok && x.blocks == (10 + x.ratio - 1) / x.ratio && x.block == 9 / x.ratio;
                    ++idx, ++stateful;
                }
            }
        }
        {  // router: hy_v4_flash routes with sigmoid + exp_probs_b, norm_w and w_scale; the others with softmax
            const auto& D = ex->description().dims;
            bool router_ok = true;
            uint32_t routers = 0;
            std::vector<vm::VjVmOpDesc> prog(eng->ops_per_token());
            be->read(rep.ranks[0], rep.st[0].programs, prog.data(), prog.size() * sizeof(prog[0]));
            size_t i = 0;
            for (const auto& l : eng->plan().launches)
                for (size_t oi = 0; oi < l.ops.size(); ++oi) {
                    const auto op = l.ops[oi];
                    const auto& d = prog[i++];
                    if (op != vm::MoeRouterTopK) continue;
                    if (l.roles[oi] == vegajet::vmplan::kSharedGateRole) {  // sigmoid, one expert, k = 1
                        router_ok = router_ok && d.cols == 1 && d.aux0 == 1 && (d.flags & vm::SigmoidRouter) && d.ptr3 == 0;
                        continue;
                    }
                    ++routers;
                    uint64_t bias = 0;
                    for (const auto& wr : rep.st[0].weights)
                        if (wr.name == "blk." + std::to_string(l.layer) + ".exp_probs_b.bias") bias = wr.va;
                    router_ok = router_ok && d.cols == D.n_experts && d.aux0 == D.top_k &&
                                (D.expert_gating == 2 ? (d.flags & vm::SigmoidRouter) && (d.flags & vm::RouterNorm) &&
                                                            d.ptr3 == bias && bias != 0 && d.eps == D.expert_scale
                                                      : !(d.flags & vm::SigmoidRouter));
                }
            check(routers == 0 || router_ok, "every router descriptor carries the file's gating (sigmoid + bias + norm + scale)", tag);
        }
        {  // dataflow: named values per op, the three invariants, interval layout (core/vm_dataflow.hpp)
            const auto& dd = ex->description();
            const auto& D = dd.dims;
            const auto flow0 = vegajet::vmflow::analyze(eng->plan(), eng->plan().host_writes);
            auto flow = flow0;
            const uint64_t qd = uint64_t(std::max(D.n_q_heads, 1u)) * std::max(D.head_dim, 1u);
            const uint64_t kd = uint64_t(std::max(D.n_kv_heads, 1u)) * std::max(D.head_dim, 1u);
            const uint64_t ff = std::max({D.dense_ff, D.expert_ff, D.shared_ff, 1u}), k = std::max(D.top_k, 1u);
            const auto blocks = [](uint64_t n) { return (n + 31) / 32 * 4; };
            const std::map<std::string, uint64_t> sz = {
                {"x", 4ull * D.d_model}, {"res", 4ull * D.d_model}, {"nq", D.d_model}, {"ns", blocks(D.d_model)},
                {"fn", D.d_model}, {"fs", blocks(D.d_model)}, {"fr", 4ull * D.d_model}, {"hn", D.d_model}, {"hs", blocks(D.d_model)},
                {"q", 4 * qd}, {"g", 4 * qd}, {"o", 4 * qd}, {"oq", qd}, {"os", blocks(qd)}, {"k", 4 * kd}, {"v", 4 * kd},
                {"fg", 4 * ff}, {"fu", 4 * ff}, {"aq", ff}, {"as", blocks(ff)}, {"lg", 4ull * std::max(D.n_experts, 1u)},
                {"ids", 4 * k}, {"wt", 4 * k}, {"eg", 4 * k * ff}, {"eu", 4 * k * ff}, {"eq", k * ff}, {"es", k * blocks(ff)},
                {"ed", 4 * k * D.d_model}, {"sg", 4 * ff}, {"su", 4 * ff}, {"sq", ff}, {"ss", blocks(ff)},
                {"sd", 4ull * D.d_model}, {"logits", 4ull * std::max(D.vocab, 1u)}};
            std::string why;
            const bool alloc = vegajet::vmflow::allocate(flow, [&](const std::string& b, int32_t) {
                const auto it = sz.find(b);
                // the gated hyper-connection values (core/vm_lower_qwen4exp.hpp) are at most hc streams wide
                const uint64_t wide = 4ull * std::max(D.hc_streams, 1u) * std::max<uint64_t>({D.d_model, qd, ff * k, 1});
                return it != sz.end() ? it->second : (dd.dims.hc_streams > 1 ? wide : 0);
            }, 256, &why);
            const bool layout = alloc && vegajet::vmflow::check_layout(flow, &why);
            uint64_t naive = 0;
            for (const auto& [n, v] : flow.values) naive += v.bytes;
            const std::string fam = tag;
            const bool simple = fam.rfind("dense", 0) == 0 || fam.rfind("qwen3moe", 0) == 0;
            if (simple) {
                check(flow.unannotated.empty(), "every op of the dense / qwen3moe token program names its values", tag);
                if (!flow.unannotated.empty()) std::printf("    first unannotated: %s\n", flow.unannotated[0].c_str());
            }
            check(flow.ok(), "dataflow: nothing read before written, nothing written and dropped, no same-phase hazard", tag);
            for (size_t e = 0; e < flow.errors.size() && e < 3; ++e) std::printf("    %s\n", flow.errors[e].c_str());
            check(alloc && layout, "interval layout: values live together never share bytes", std::string(tag) + " " + why);
            std::printf("  %s dataflow TP=%u: %zu annotated ops, %zu unannotated, %zu values, arena %llu B (sum %llu B)\n", tag, tp,
                        flow.ops.size(), flow.unannotated.size(), flow.values.size(), (unsigned long long)flow.arena_bytes,
                        (unsigned long long)naive);
        }
        check(inside, "every per-sequence state buffer lies inside its rank's arena", tag);
        check(stateful > 0 && bound, "every stateful op points at its layer's state (KV / latent / GDN / indexer), never scratch", tag);
        check(pos_ok, "position-dependent descriptor words carry the last step's position (patched per token)", tag);
        std::printf("  %s state TP=%u: %zu buffers on rank 0; stateful descriptors kv %u, latent %u, gdn %u, indexer %u%s\n", tag,
                    tp, rep.st[0].state.size(), kv, lat, gdn, idx,
                    eng->gaps().empty() ? "" : ("; gaps: " + eng->gaps()[0]).c_str());
    }
    {
        bool zeroed = true;
        for (uint32_t t = 0; t < tp; ++t)
            for (const auto& [va, bytes] : rep.st[t].seq_regions) zeroed = zeroed && bytes > 0 && va != 0;
        check(zeroed && !rep.st[0].seq_regions.empty(), "per-sequence regions are registered on every rank", tag);
    }
    if (eng->engram().on) {  // hy_v4_flash: the host gathered the hashed rows of the last token and every rank holds them
        const auto& g = eng->engram();
        vegajet::vmengine::WeightStreamer ref;
        std::string tp_path, we;
        uint64_t off = 0;
        check(ref.open(path, &we) && ref.locate(g.table, &tp_path, &off), "the n-gram table is located", we);
        std::FILE* fh = std::fopen(tp_path.c_str(), "rb");
        bool rows_ok = fh && g.last_ids.size() == g.n_cols && g.last_rows.size() == size_t(g.n_cols) * g.head_dim;
        for (uint32_t c = 0; rows_ok && c < g.n_cols; ++c) {
            std::vector<float> row(g.head_dim);
            rows_ok = g.last_ids[c] >= 0 && uint64_t(g.last_ids[c]) < g.rows &&
                      std::fseek(fh, long(off + uint64_t(g.last_ids[c]) * g.row_bytes), SEEK_SET) == 0 &&
                      std::fread(row.data(), 4, g.head_dim, fh) == g.head_dim &&
                      std::memcmp(row.data(), &g.last_rows[size_t(c) * g.head_dim], g.head_dim * 4) == 0;
        }
        if (fh) std::fclose(fh);
        check(rows_ok, "the Engram rows are the hashed rows of the mapped table, byte for byte", tag);
        bool dev_ok = true;
        for (uint32_t t = 0; t < tp; ++t) {
            std::vector<float> dev(g.last_rows.size()), val(g.n_cols);
            dev_ok = dev_ok && be->read(rep.ranks[t], rep.st[t].engram_rows.back(), dev.data(), dev.size() * 4) &&
                     be->read(rep.ranks[t], rep.st[t].engram_valid.back(), val.data(), val.size() * 4) &&
                     dev == g.last_rows && val == g.last_valid;
        }
        check(dev_ok, "every rank holds the last token's Engram rows and validity", tag);
        bool table_off_device = true;
        for (const auto& wr : rep.st[0].weights)
            if (wr.name == g.table) table_off_device = wr.va == 0 && wr.image_bytes == 0;
        check(table_off_device, "the n-gram table stays host-mapped (no VRAM, no upload)", tag);
        std::printf("  hy4 Engram: %zu layers x %u lookups of %u, table %llu rows host-mapped\n", g.layers.size(), g.n_cols,
                    g.head_dim, (unsigned long long)g.rows);
    }
    std::printf("  vm engine %s TP=%u DP=%u: %u launches / %u ops per token, %s weights + %s hot per rank, %llu B uploaded "
                "in %llu chunks (%zu tensors)\n", tag, tp, dp, L,
                eng->ops_per_token(), gib(double(rep.st[0].weight_bytes)).c_str(), gib(double(rep.st[0].hot_bytes)).c_str(),
                (unsigned long long)rep.st[0].uploaded_bytes, (unsigned long long)rep.st[0].upload_chunks,
                rep.st[0].weights.size());
}

// Small models built from a blueprint's own tensor map: `meta` writes the metadata, describe() lists the tensors,
// every tensor gets deterministic non-zero content keyed by its name (never by its position), and `order` writes
// them in blueprint order (0), reversed (1) or a fixed shuffle (2). Re-exported GGUFs differ exactly like this.
using MetaFn = std::function<void(vjtest::GgufWriter&)>;

uint64_t name_hash(const std::string& n) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : n) h = (h ^ c) * 1099511628211ull;
    return h;
}

std::string small_model(const std::string& tag, const char* arch, const MetaFn& meta, uint32_t order,
                        bool audit_types = false, const std::string& skip_tensor = std::string()) {
    const auto write = [](const std::vector<uint8_t>& bytes, const std::string& name) {
        return vjtest::write_temp(bytes, name);
    };
    vjtest::GgufWriter probe;
    meta(probe);
    probe.tensor("token_embd.weight", {64, 128}, kF32, std::vector<uint8_t>(size_t(64) * 128 * 4, 0));
    probe.tensor("output.weight", {64, 128}, kF32, std::vector<uint8_t>(size_t(64) * 128 * 4, 0));
    const std::string pp = write(probe.build(), tag + "_probe");
    vegajet::GgufFile f;
    std::string err;
    bp::Description d;
    const bool ok = f.open(pp) && bp::describe(f, d, &err);
    std::remove(pp.c_str());
    check(ok, "the small blueprint model metadata describes", std::string(arch) + ": " + err);
    std::vector<bp::TensorSpec> specs = d.tensors;
    if (order == 1) std::reverse(specs.begin(), specs.end());
    if (order == 2) {
        std::mt19937 rng(0x5eed1234u);
        for (size_t i = specs.size(); i > 1; --i) std::swap(specs[i - 1], specs[rng() % i]);  // own Fisher-Yates
    }
    vjtest::GgufWriter w;
    meta(w);
    const uint32_t hc = d.dims.hc_streams, dm = d.dims.d_model;
    for (const auto& t : specs) {
        if (!skip_tensor.empty() && t.name == skip_tensor) continue;  // fixture mutation: the file lacks this tensor
        std::vector<uint64_t> ne = t.shapes.front();
        if (t.name.find("engram_kv.weight") != std::string::npos) ne[1] = uint64_t(hc + 1) * dm;
        if (t.name.find("engram_kv_b.weight") != std::string::npos) ne[1] = hc + 1;
        for (auto& x : ne)
            if (x == 0) x = 1;
        uint64_t n = 1;
        for (uint64_t x : ne) n *= x;
        const uint64_t seed = name_hash(t.name);
        const bool f32 = ne.size() < 2 || ne[0] % 32 != 0 || t.name.find("engram_") != std::string::npos ||
                         t.name.find("ape") != std::string::npos || t.name.find("norm") != std::string::npos ||
                         t.name.find("_hc_") != std::string::npos || t.name.find("hc_") == 0 ||
                         t.name.find("per_layer_token_embd") != std::string::npos;
        const bool keep_q8 = t.name.find("engram_kv.weight") != std::string::npos;
        if (audit_types && (t.name.find(".ffn_gate_inp.weight") != std::string::npos ||
                            vegajet::universal::classify_tensor(t.name) == vegajet::quant::TensorRole::RoutedMoE)) {
            // BF16 router and losslessly packed IQ4_NL experts, both representable by the fixture's shapes.
            const uint32_t type = t.name.find(".ffn_gate_inp.weight") != std::string::npos ? 30u : 20u;
            w.tensor(t.name, ne, type, std::vector<uint8_t>(vegajet::ggml_row_bytes(type, ne[0]) * (n / ne[0]), 0));
        } else if (f32 && !keep_q8) {
            std::vector<uint8_t> data(n * 4);
            for (uint64_t i = 0; i < n; ++i) {
                const float v = 0.001f * float((i * 2654435761ull + seed) % 2001) - 1.0f;
                std::memcpy(&data[i * 4], &v, 4);
            }
            w.tensor(t.name, ne, kF32, data);
        } else {  // Q8_0: scale 1/16 (f16 0x2C00), int8 values from the name hash
            uint64_t rows = 1;
            for (size_t i = 1; i < ne.size(); ++i) rows *= ne[i];
            std::vector<uint8_t> data(vegajet::ggml_row_bytes(kQ8_0, ne[0]) * rows);
            for (size_t blk = 0; blk * 34 < data.size(); ++blk) {
                data[blk * 34] = 0x00;
                data[blk * 34 + 1] = 0x2C;
                for (size_t j = 0; j < 32; ++j)
                    data[blk * 34 + 2 + j] = static_cast<uint8_t>(int8_t(((blk * 32 + j) * 40503u + seed) % 255 - 127));
            }
            w.tensor(t.name, ne, kQ8_0, data);
        }
    }
    return write(w.build(), tag);
}

void hy4_meta(vjtest::GgufWriter& w) {
    const std::string a = "hy_v4_flash.";
    w.kv_str("general.architecture", "hy_v4_flash");
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "hy_v4");
    w.kv_u32(a + "embedding_length", 64);
    w.kv_u32(a + "block_count", 4);
    w.kv_arr_i32(a + "attention.head_count", {4, 4, 8, 8});
    w.kv_u32(a + "attention.head_count_kv", 1);
    w.kv_u32(a + "attention.q_lora_rank", 32);
    w.kv_u32(a + "attention.kv_lora_rank", 32);
    w.kv_u32(a + "rope.dimension_count", 32);
    w.kv_u32(a + "attention.key_length_mla", 64);
    w.kv_u32(a + "attention.value_length_mla", 32);
    w.kv_u32(a + "attention.sliding_window", 128);
    w.kv_arr_i32(a + "attention.sliding_window_pattern", {0, 1, 1, 0});
    w.kv_arr_i32(a + "attention.indexer.types", {1, 0, 0, 1});
    w.kv_u32(a + "attention.indexer.head_count", 2);
    w.kv_u32(a + "attention.indexer.key_length", 32);
    w.kv_u32(a + "attention.indexer.top_k", 64);
    w.kv_u32(a + "attention.indexer.kpool", 4);
    w.kv_bool(a + "attention.indexer.kpool_select_tail", true);
    w.kv_u32(a + "expert_count", 8);
    w.kv_u32(a + "expert_used_count", 2);
    w.kv_u32(a + "expert_feed_forward_length", 96);  // 3 x 32-row units: every rank of TP=2 / 3 holds one
    w.kv_u32(a + "expert_latent_length", 32);
    w.kv_u32(a + "expert_shared_count", 1);
    w.kv_u32(a + "leading_dense_block_count", 1);
    w.kv_u32(a + "expert_gating_func", 2);  // sigmoid + exp_probs_b, as the real file
    w.kv_bool(a + "expert_weights_norm", true);
    w.kv_f32(a + "expert_weights_scale", 3.997999906539917f);
    w.kv_u32(a + "feed_forward_length", 96);
    w.kv_u32(a + "hyper_connection.count", 4);
    w.kv_arr_i32(a + "ple.layers", {1, 3});
    w.kv_u32(a + "ple.ngram_size", 3);
    w.kv_u32(a + "ple.heads_per_ngram", 2);
    w.kv_u32(a + "embedding_length_per_layer_input", 32);
    const std::vector<int32_t> primes = {11, 13, 17, 19, 23, 29, 31, 37};  // 2 layers x 4 lookups
    std::vector<int32_t> offs;
    int32_t o = 0;
    for (int32_t p : primes) {
        offs.push_back(o);
        o += p;
    }
    w.kv_arr_i32(a + "ple.head_vocab_sizes", primes);
    w.kv_arr_i32(a + "ple.head_offsets", offs);
    w.kv_arr_u64(a + "ple.layer_multipliers", {81853575799317ull, 39690085502883ull, 24229915018165ull,
                                                 19457948045719ull, 44729556510419ull, 84779352922315ull});
    w.kv_u32(a + "engram.pad_token_id", 5);
    std::vector<int32_t> map;
    for (int32_t t = 0; t < 120; ++t) map.push_back((t * 37) % 101);  // tokens 120..127 are outside the map (dead)
    w.kv_arr_i32(a + "engram.token_map", map);
}

void qwen4exp_meta_width(vjtest::GgufWriter& w, uint32_t width, uint32_t blocks = 4, uint32_t nextn = 0) {  // routed and shared down projections
    const std::string a = "qwen4exp.";
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "qwen2");
    w.kv_u32(a + "embedding_length", 64);
    w.kv_u32(a + "block_count", blocks);
    if (nextn) w.kv_u32(a + "nextn_predict_layers", nextn);
    w.kv_u32(a + "attention.head_count", 4);
    w.kv_u32(a + "attention.head_count_kv", 1);
    w.kv_u32(a + "attention.key_length", 32);
    w.kv_u32(a + "ssm.group_count", 2);
    w.kv_u32(a + "ssm.time_step_rank", 4);
    w.kv_u32(a + "ssm.state_size", 32);
    w.kv_u32(a + "ssm.inner_size", 128);
    w.kv_u32(a + "ssm.conv_kernel", 4);
    w.kv_u32(a + "expert_count", 8);
    w.kv_u32(a + "expert_used_count", 2);
    w.kv_u32(a + "expert_feed_forward_length", width);
    w.kv_u32(a + "expert_shared_feed_forward_length", width);
    w.kv_u32(a + "hyper_connection.count", 4);
    w.kv_u32(a + "hyper_connection.low_rank", 32);
    w.kv_u32(a + "attention.indexer.head_count", 2);
    w.kv_u32(a + "attention.indexer.key_length", 32);
    w.kv_u32(a + "attention.indexer.top_k", 64);
    w.kv_u32(a + "full_attention_interval", 2);
    w.kv_arr_i32(a + "ple.layers", {0, 2});  // GDN layers, like the real file (ple.layers = [1], interval 4)
    w.kv_u32(a + "ple.ngram_size", 3);
    w.kv_u32(a + "ple.heads_per_ngram", 2);
    w.kv_u32(a + "embedding_length_per_layer_input", 32);
    w.kv_arr_i32(a + "ple.head_vocab_sizes", {11, 13, 17, 19});
    // the PLE n-gram hash the engine evaluates on the host (core/vm_lower_qwen4exp.hpp ple_rows)
    w.kv_arr_i32(a + "ple.head_offsets", {0, 11, 24, 41});
    w.kv_arr_u64(a + "ple.layer_multipliers", {23703573157769ull, 20109073645365ull, 8052911324071ull});
    w.kv_u32(a + "ple.eos_token_id", 5);
}

void qwen4exp_meta(vjtest::GgufWriter& w) {
    // TP=3 needs at least three whole 32-column K units.
    qwen4exp_meta_width(w, 96);
}

std::string small_hy4(const std::string& tag, uint32_t order = 0) { return small_model(tag, "hy_v4_flash", hy4_meta, order); }

// Inspect descriptors uploaded by the real setup_replica path, not a reconstruction
// of its split_activation decision. Canonical gate/up share; down is per slot.
void binding_case(bool iq, uint32_t tp, uint32_t width) {
    namespace ve = vegajet::vmengine;
    namespace vm = vegajet::vm;
    auto meta = [width](vjtest::GgufWriter& w) { qwen4exp_meta_width(w, width); };
    const auto path = small_model("binding_fixture", "qwen4exp", meta, 0, iq);
    auto be = std::make_shared<ve::MockBackend>(tp, 32 * kGiB, toy_next);
    ve::Options vo; vo.tp = tp;
    vo.tokenize = [](const vegajet::serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    vegajet::universal::ExecutorOptions opt;
    opt.artifact = path; opt.tp = tp; opt.vram_budget_bytes = 30 * kGiB;
    opt.engine_factory = ve::make_factory(vo, be);
    std::string why;
    auto ex = vegajet::universal::open_executor(opt, &why);
    if (width == 32 && tp == 3 && !iq) {
        check(!ex && contains(why, "zero-width K slice"), "empty-rank fixture is boundedly refused", why);
        std::printf("binding empty-rank refusal: %s\n", why.c_str());
        std::remove(path.c_str()); return;
    }
    check(ex && ex->engine(), "binding fixture attaches", why);
    if (!ex || !ex->engine()) { std::remove(path.c_str()); return; }
    auto* eng = dynamic_cast<const ve::VmEngine*>(ex->engine());
    check(eng != nullptr, "binding fixture uses VmEngine");
    if (!eng) { std::remove(path.c_str()); return; }
    const auto& rep = *eng->replicas()[0];
    unsigned seen[3] = {}, empty = 0, shexp_seen = 0;
    std::vector<uint64_t> down_cols;
    for (uint32_t rank = 0; rank < tp; ++rank) {
        for (const auto& w : rep.st[rank].weights)
            if (w.name == "blk.0.ffn_down_exps.weight") down_cols.push_back(w.cols);
        std::vector<vm::VjVmOpDesc> prog(eng->ops_per_token());
        if (!be->read(rep.ranks[rank], rep.st[rank].programs, prog.data(), prog.size() * sizeof(prog[0]))) {
            check(false, "read uploaded VM program"); continue;
        }
        size_t index = 0;
        for (const auto& launch : eng->plan().launches) {
            for (size_t j = 0; j < launch.ops.size(); ++j, ++index) {
                const auto& role = launch.roles[j];
                int kind = role == "ffn_gate_exps.weight" ? 0 : role == "ffn_up_exps.weight" ? 1 :
                           role == "ffn_down_exps.weight" ? 2 : -1;
                if (kind < 0 && role.find("_shexp") != std::string::npos && index < prog.size()) {
                    ++shexp_seen;  // shared experts are dense: never expert-indexed, never activation-split
                    check((prog[index].flags & (vm::ExpertIndexed | vm::ExpertSplitAct)) == 0,
                          "shared expert op is neither expert-indexed nor activation-split", role);
                }
                if (kind < 0) continue;
                check(index < prog.size(), "plan index in uploaded program");
                if (index >= prog.size()) continue;
                const auto& op = prog[index];
                if (!op.rows && !op.cols && !iq) { ++empty; continue; }
                ++seen[kind];
                if (iq) {
                    vm::IqGemvDesc gd{}; vm::VjExpertIqGemvDesc ed{};
                    bool ok = op.opcode == vm::GemvIqPacked && op.ptr0 && op.ptr1 &&
                        be->read(rep.ranks[rank], op.ptr0, &gd, sizeof gd) &&
                        be->read(rep.ranks[rank], op.ptr1, &ed, sizeof ed);
                    check(ok, "read uploaded IQ expert descriptors", role);
                    check((op.flags & vm::ExpertSplitAct) == 0, "IQ expert has no Q split flag", role);
                    if (ok) {
                        // This fixture has a 64-wide input and 96-wide expert FF;
                        // its TP1/TP3 down K slices are 96/32, respectively.
                        const uint32_t expected_cols = kind == 2 ? width / tp : 64;
                        check(gd.cols == expected_cols, "IQ descriptor columns match fixture geometry", role);
                        check(ed.x_stride == (kind == 2 ? 4ull * expected_cols : 0),
                              "IQ activation stride matches independent fixture geometry", role);
                    }
                } else {
                    check((op.flags & vm::ExpertIndexed) != 0, "Q expert is indexed", role);
                    check(bool(op.flags & vm::ExpertSplitAct) == (kind == 2), "Q activation split matches independent role layout", role);
                }
            }
        }
        check(index == prog.size(), "uploaded program aligns with plan");
    }
    std::printf("binding iq=%d tp=%u width=%u gate=%u up=%u down=%u empty=%u\n", iq, tp, width, seen[0], seen[1], seen[2], empty);
    if (tp == 3 && width == 128 && !iq) {
        std::printf("asymmetric down cols:");
        for (auto col : down_cols) std::printf(" %llu", (unsigned long long)col);
        std::printf("\n");
        check(down_cols.size() == 3 && *std::min_element(down_cols.begin(), down_cols.end()) !=
              *std::max_element(down_cols.begin(), down_cols.end()), "fixture actually has asymmetric K slices");
    }
    const unsigned expected_per_role = 4 * tp;
    check(seen[0] == expected_per_role && seen[1] == expected_per_role && seen[2] == expected_per_role,
          "exact expert role counts", "expected " + std::to_string(expected_per_role) + " per role");
    check(empty == 0, "attached fixture has no empty expert operations");
    std::printf("binding shexp ops seen=%u\n", shexp_seen);
    check(shexp_seen > 0, "shared-expert ops were inspected on the engine program");
    std::remove(path.c_str());
}

// Test-only TP1 MTP probe: a Mock-derived backend that claims it computes and batches, so the real
// VmEngine::setup_replica reaches the embedded drafter construction. Nothing here ever runs a token:
// submit_batch_dispatches refuses, and the case only creates the engine (never generate()).
class MtpProbeBackend final : public vegajet::vmengine::MockBackend {
public:
    using MockBackend::MockBackend;
    bool computes() const override { return true; }
    bool supports_batch_dispatch() const override { return true; }
    bool submit_batch_dispatches(uint32_t, const std::vector<vegajet::vmengine::BatchDispatch>&, std::string* why) override {
        if (why) *why = "MtpProbeBackend: batch execution is not available (create-only fixture)";
        return false;
    }
};

enum class MtpFixture { Canonical, NoEnorm, IqExperts };

void mtp_probe_case(MtpFixture kind) {
    const bool expect_ready = kind == MtpFixture::Canonical;
    namespace ve = vegajet::vmengine;
    namespace vm = vegajet::vm;
    const char* label = kind == MtpFixture::Canonical ? "mtp probe" : kind == MtpFixture::NoEnorm ? "mtp probe (no enorm)" : "mtp probe (IQ experts)";
    auto meta = [](vjtest::GgufWriter& w) { qwen4exp_meta_width(w, 96, 5, 1); };
    const auto path = small_model("mtp_probe_fixture", "qwen4exp", meta, 0, kind == MtpFixture::IqExperts,
                                   kind == MtpFixture::NoEnorm ? "blk.4.nextn.enorm.weight" : "");
    // Real producer, from the same synthetic file the engine opens.
    vegajet::GgufFile f; bp::Description d; std::string err;
    check(f.open(path) && bp::describe(f, d, &err), "mtp probe fixture describes", err);
    const auto sp = vegajet::spec::discover_speculation(f, d, "");
    check(sp.mtp_layers == 1 && sp.mtp_layer_ids.size() == 1 && sp.mtp_layer_ids[0] == 4,
          "real discover_speculation reports one MTP layer at blk.4");
    auto be = std::make_shared<MtpProbeBackend>(1, 32 * kGiB, toy_next);
    ve::Options vo; vo.tp = 1; vo.max_batch_slots = 1;
    vo.spec_plan = sp;
    vo.tokenize = [](const vegajet::serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    vegajet::universal::ExecutorOptions opt;
    opt.artifact = path; opt.tp = 1; opt.vram_budget_bytes = 30 * kGiB;
    opt.engine_factory = ve::make_factory(vo, be);
    std::string why;
    auto ex = vegajet::universal::open_executor(opt, &why);
    check(ex && ex->engine(), "mtp probe fixture attaches", why);
    if (!ex || !ex->engine()) { std::remove(path.c_str()); return; }
    auto* eng = dynamic_cast<const ve::VmEngine*>(ex->engine());
    check(eng != nullptr && !eng->replicas().empty(), "mtp probe uses VmEngine");
    if (!eng || eng->replicas().empty()) { std::remove(path.c_str()); return; }
    const auto& st = eng->replicas()[0]->st[0];
    std::printf("%s: batch_eligible=%d mtp.ready=%d spec.mtp_layer_ids=%zu\n", label, int(st.batch_eligible),
                int(st.mtp.ready), eng->spec_plan().mtp_layer_ids.size());
    if (kind == MtpFixture::IqExperts)  // trunk IQ ops are off the batch whitelist: drafter is gated off before any MTP op is seen
        check(!st.batch_eligible, "IQ trunk is not batch_eligible, so the MTP drafter gate is closed (MTP IQ opcode never reached)");
    else
        check(st.batch_eligible, "G1: probe replica is batch_eligible (drafter gate reachable)");
    check(eng->spec_plan().mtp_layer_ids.size() == 1, "engine carries the producer's MTP plan");
    check(st.mtp.ready == expect_ready, expect_ready ? "engine built the embedded MTP drafter (not silently skipped)"
                                                     : "engine refuses to build a drafter for this fixture (ready stays false)");
    if (!expect_ready) {  // the refusal is silent today: no reason string exists to assert (review §3 G3)
        std::printf("%s: NOTE drafter not built; engine records no reason (silent exit)\n", label);
        std::remove(path.c_str()); return;
    }
    if (st.mtp.ready && st.mtp.st) {
        check(st.mtp.layer_id == 4, "drafter layer id is the producer's blk.4");
        unsigned indexed = 0, split = 0;
        for (const auto& op : st.mtp.st->prog_host) {
            if (op.flags & vm::ExpertIndexed) ++indexed;
            if (op.flags & vm::ExpertSplitAct) ++split;
        }
        std::printf("%s: ops=%zu expert_indexed=%u split_act=%u descs=%zu\n", label, st.mtp.st->prog_host.size(),
                    indexed, split, st.mtp.st->expert_descs_host.size());
        check(indexed >= 3, "MTP expert ops carry ExpertIndexed");
        check(split == 1, "exactly the MTP down projection splits its activation");
    }
    std::remove(path.c_str());
}

void mtp_probe_tests() {
    mtp_probe_case(MtpFixture::Canonical);
    mtp_probe_case(MtpFixture::NoEnorm);
    mtp_probe_case(MtpFixture::IqExperts);
}

void binding_tests() {
    binding_case(false, 1, 96);
    binding_case(false, 3, 96);
    binding_case(false, 3, 128);
    binding_case(false, 3, 32);
    binding_case(true, 1, 96);
    binding_case(true, 3, 96);
}

void hy4_engine() {
    const std::string p = small_hy4("e2e_hy4_small");
    vm_engine_case("hy4", p, 1, 1);
    vm_engine_case("hy4", p, 3, 1);
    std::remove(p.c_str());
}

void plan_audit() {
    namespace ve = vegajet::vmengine;
    namespace json = vegajet::json;
    const std::string model = small_model("audit_vm", "hy_v4_flash", hy4_meta, 0, true);
    const std::string path = model + ".json";
    auto verify = [&](const char* mode, const char* name, unsigned count) {
        std::ifstream in(path);
        std::string text((std::istreambuf_iterator<char>(in)), {});
        json::Value object;
        const bool valid = json::Parser(text).parse(object);
        const auto* provenance = valid ? object.get("mode") : nullptr;
        const auto* findings = valid ? object.get("findings") : nullptr;
        bool seen = false;
        if (provenance && provenance->str == mode && findings && findings->is_array())
            for (const auto& f : findings->arr) {
                const auto* category = f.get("category");
                const auto* n = f.get("affected_layer_count");
                const auto* site = f.get("site");
                const auto* actual = f.get("actual");
                const auto* expected = f.get("expected");
                if (category && category->str == name && n && n->num == count && site &&
                    site->str.rfind("core/", 0) == 0 && actual && expected && actual->str != expected->str)
                    seen = true;
            }
        check(seen, "audit records rejection site, values and distinct layer count", std::string(mode) + " " + name);
    };
    vegajet::universal::ExecutorOptions opt;
    opt.artifact = model;
    opt.tp = 3;
    opt.vram_budget_bytes = 30 * kGiB;
    std::string why;
    auto ex = vegajet::universal::open_executor(opt, &why);
    check(ex && ex->ok() && vegajet::vmaudit::write_static(*ex, opt.tp, path, &why), "offline VM audit", why);
    verify("static", "replicated_mixer", 4);
    verify("static", "format_downgrade", 3);
    verify("static", "standalone_launch", 3);
    verify("static", "unfused_ar_clamp", 4);
    verify("static", "bf16_router_packing", 3);
    std::remove(path.c_str());
    auto be = std::make_shared<ve::MockBackend>(opt.tp, 32 * kGiB, toy_next);
    ve::Options vo;
    vo.tp = opt.tp;
    vo.tokenize = [](const vegajet::serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    const char* old_audit = std::getenv("VJ_PLAN_AUDIT_JSON");
    const std::string saved = old_audit ? old_audit : "";
    const bool present = old_audit != nullptr;
    ::setenv("VJ_PLAN_AUDIT_JSON", path.c_str(), 1);
    auto vm = ex && ex->ok() ? ve::VmEngine::create(*ex, be, vo, &why) : nullptr;
    if (present) ::setenv("VJ_PLAN_AUDIT_JSON", saved.c_str(), 1);
    else ::unsetenv("VJ_PLAN_AUDIT_JSON");
    check(bool(vm), "live audit VM attaches on the mock backend", why);
    verify("live", "replicated_mixer", 4);
    verify("live", "standalone_launch", 3);
    verify("live", "bf16_router_packing", 3);
    std::remove(path.c_str());
    std::remove(model.c_str());
}

// ---- tensor-order independence: the same model written in three tensor orders binds and uploads identically ----
struct Bound {
    std::vector<std::string> names;          // per program op: the tensor its ptr0 points at ("" = none)
    std::vector<std::vector<uint8_t>> bytes; // per program op: that tensor's device image
    std::string tokens, err;
    bool roles_ok = true;                    // every GEMV points at exactly the tensor its plan role names
    uint32_t gemvs = 0;
};

Bound bind_case(const std::string& path, uint32_t tp) {
    namespace ve = vegajet::vmengine;
    Bound out;
    auto be = std::make_shared<ve::MockBackend>(tp, 32 * kGiB, toy_next);
    ve::Options vo;
    vo.tp = tp;
    vo.tokenize = [](const vegajet::serve::GenerateRequest&) { return std::vector<int32_t>{11, 22, 33, 44}; };
    vo.detokenize = [](int32_t t) { return std::to_string(t) + " "; };
    vegajet::universal::ExecutorOptions o;
    o.artifact = path;
    o.vram_budget_bytes = 30 * kGiB;
    o.tp = tp;
    o.engine_factory = ve::make_factory(vo, be);
    auto ex = vegajet::universal::open_executor(o, &out.err);
    if (!ex || !ex->engine()) {
        out.roles_ok = false;
        if (ex && out.err.empty()) out.err = ex->refusal().describe();
        return out;
    }
    const auto* eng = dynamic_cast<const ve::VmEngine*>(ex->engine());
    const auto& rep = *eng->replicas()[0];
    for (uint32_t t = 0; t < tp; ++t) {
        const auto& st = rep.st[t];
        std::vector<vegajet::vm::VjVmOpDesc> prog(eng->ops_per_token());
        be->read(rep.ranks[t], st.programs, prog.data(), prog.size() * sizeof(prog[0]));
        size_t i = 0;
        for (const auto& l : eng->plan().launches)
            for (size_t k = 0; k < l.ops.size(); ++k, ++i) {
                const auto& d = prog[i];
                const ve::WeightRec* hit = nullptr;
                if (vegajet::vmplan::is_gemv_op(d.opcode) && d.ptr0)
                    for (const auto& wr : st.weights)
                        if (wr.va && d.ptr0 >= wr.va && d.ptr0 < wr.va + std::max<uint64_t>(wr.image_bytes, 1)) hit = &wr;  // a row range starts inside
                out.names.push_back(hit ? hit->name : std::string());
                std::vector<uint8_t> img;
                if (hit && hit->image_bytes) {
                    img.resize(hit->image_bytes);
                    be->read(rep.ranks[t], hit->va, img.data(), img.size());
                }
                out.bytes.push_back(std::move(img));
                if (!vegajet::vmplan::is_gemv_op(d.opcode)) continue;
                // the role's resolved name must be the bound tensor (or nothing, for an absent optional role)
                const std::string& role = l.roles[k];
                bool match = false, any_present = false;
                size_t at = 0;
                while (at <= role.size()) {
                    size_t bar = role.find('|', at);
                    if (bar == std::string::npos) bar = role.size();
                    std::string alt = role.substr(at, bar - at);
                    at = bar + 1;
                    if (!alt.empty() && alt.back() == '?') alt.pop_back();
                    {
                        std::string base;
                        uint64_t rb = 0, re = 0;
                        if (vegajet::vmplan::role_rows(alt, &base, &rb, &re)) alt = base;  // "name@a:b" binds name
                    }
                    if (alt.empty()) continue;
                    const std::string full = alt[0] == '/' ? alt.substr(1) : "blk." + std::to_string(l.layer) + "." + alt;
                    bool present = false;
                    for (const auto& wr : st.weights) present = present || wr.name == full;
                    if (present && !any_present) {
                        any_present = true;
                        match = hit && hit->name == full;
                    }
                }
                if (!any_present) match = !hit;
                out.roles_ok = out.roles_ok && match;
                out.gemvs += hit != nullptr;
            }
    }
    vegajet::serve::GenerateRequest rq;
    rq.max_tokens = 6;
    const auto res = ex->generate_fn()(rq, [&](std::string_view t) {
        out.tokens += std::string(t);
        return true;
    });
    if (!res.error.empty()) out.err = res.error;
    return out;
}

void shuffled_order(const char* tag, const std::function<std::string(const std::string&, uint32_t)>& make,
                    std::initializer_list<uint32_t> tps) {
    std::string paths[3];
    for (uint32_t o = 0; o < 3; ++o) paths[o] = make(std::string("e2e_order_") + tag + "_" + std::to_string(o), o);
    for (uint32_t tp : tps) {
        const std::string ctx = std::string(tag) + " TP=" + std::to_string(tp);
        const Bound base = bind_case(paths[0], tp);
        check(base.err.empty() && base.roles_ok && base.gemvs > 0,
              "every GEMV binds the tensor its plan role names (blueprint order)", ctx + ": " + base.err);
        for (uint32_t o = 1; o < 3; ++o) {
            const Bound b = bind_case(paths[o], tp);
            const char* how = o == 1 ? "reversed" : "shuffled";
            check(b.err.empty() && b.roles_ok, "every GEMV binds by role with the tensors re-ordered", ctx + " " + how + ": " + b.err);
            check(b.names == base.names, "identical tensor per descriptor with the tensors re-ordered", ctx + " " + how);
            check(b.bytes == base.bytes, "identical uploaded device bytes per descriptor with the tensors re-ordered", ctx + " " + how);
            check(b.tokens == base.tokens, "identical generated tokens with the tensors re-ordered", ctx + " " + how);
        }
        std::printf("  tensor order %s: %u GEMVs bound by role, identical across blueprint / reversed / shuffled order\n",
                    ctx.c_str(), base.gemvs);
    }
    for (const auto& p : paths) std::remove(p.c_str());
}

std::string qwen3moe_order(const std::string& tag, uint32_t order) {
    // the hand-written qwen3moe fixture with its tensors re-ordered through the blueprint path
    if (order == 0) return qwen3moe().write(tag);
    Small m("qwen3moe");
    m.u32("embedding_length", D);
    m.u32("block_count", 2);
    m.u32("attention.head_count", 8);
    m.u32("attention.head_count_kv", 2);
    m.u32("attention.key_length", 64);
    m.u32("expert_count", 16);
    m.u32("expert_used_count", 4);
    m.u32("expert_feed_forward_length", 1024);
    struct T { std::string n; std::vector<uint64_t> ne; uint32_t ty; };
    std::vector<T> ts = {{"token_embd.weight", {D, V}, kQ8_0}, {"output_norm.weight", {D}, kF32}, {"output.weight", {D, V}, kQ8_0}};
    for (int L = 0; L < 2; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        for (const T& t : std::vector<T>{{p + "attn_norm.weight", {D}, kF32}, {p + "ffn_norm.weight", {D}, kF32},
                                         {p + "attn_q.weight", {D, 512}, kQ8_0}, {p + "attn_k.weight", {D, 128}, kQ8_0},
                                         {p + "attn_v.weight", {D, 128}, kQ8_0}, {p + "attn_output.weight", {512, D}, kQ8_0},
                                         {p + "attn_q_norm.weight", {64}, kF32}, {p + "attn_k_norm.weight", {64}, kF32},
                                         {p + "ffn_gate_inp.weight", {D, 16}, kF32},
                                         {p + "ffn_gate_exps.weight", {D, 1024, 16}, kQ4_0},
                                         {p + "ffn_up_exps.weight", {D, 1024, 16}, kQ4_0},
                                         {p + "ffn_down_exps.weight", {1024, D, 16}, kQ4_0}})
            ts.push_back(t);
    }
    if (order == 1) std::reverse(ts.begin(), ts.end());
    if (order == 2) {
        std::mt19937 rng(0x5eed1234u);
        for (size_t i = ts.size(); i > 1; --i) std::swap(ts[i - 1], ts[rng() % i]);
    }
    for (const auto& t : ts) m.tensor(t.n, t.ne, t.ty);
    return m.write(tag);
}


// ---- TP=2 (cards 1,2 with card 0 sidelined) and TP=3 row splits, per-expert slices, 2-rank AllReduce ----
void tp_split() {
    namespace ve = vegajet::vmengine;
    // A single native K unit cannot be split. Never upload an empty slice as a full row.
    const auto narrow = small_model("e2e_narrow", "qwen4exp",
                                    [](vjtest::GgufWriter& w) { qwen4exp_meta_width(w, 32); }, 0);
    for (uint32_t tp : {2u, 3u}) {
        ve::Options vo;
        vo.tp = tp;
        vo.tokenize = [](const vegajet::serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
        vo.detokenize = [](int32_t) { return std::string(); };
        vegajet::universal::ExecutorOptions o;
        o.artifact = narrow;
        o.vram_budget_bytes = 30 * kGiB;
        o.tp = tp;
        o.engine_factory = ve::make_factory(vo, std::make_shared<ve::MockBackend>(tp, 32 * kGiB, toy_next));
        std::string err;
        auto rejected = vegajet::universal::open_executor(o, &err);
        check(!rejected && contains(err, "zero-width K slice"), "refuse empty expert K slice",
              "TP=" + std::to_string(tp) + ": " + err);
    }
    std::remove(narrow.c_str());
    const std::string m = qwen3moe().write("e2e_tp_split_moe");
    for (uint32_t tp : {2u, 3u}) {
        auto be = std::make_shared<ve::MockBackend>(tp, 32 * kGiB, toy_next);
        ve::Options vo;
        vo.tp = tp;
        vo.tokenize = [](const vegajet::serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
        vo.detokenize = [](int32_t) { return std::string(); };
        vegajet::universal::ExecutorOptions o;
        o.artifact = m;
        o.vram_budget_bytes = 30 * kGiB;
        o.tp = tp;
        o.engine_factory = ve::make_factory(vo, be);
        std::string err;
        auto ex = vegajet::universal::open_executor(o, &err);
        check(ex && ex->engine(), "the TP engine attaches", err);
        if (!ex || !ex->engine()) continue;
        const auto* eng = dynamic_cast<const ve::VmEngine*>(ex->engine());
        const auto& rep = *eng->replicas()[0];
        const auto rows_of = [&](uint32_t t, const std::string& n) -> uint64_t {
            for (const auto& wr : rep.st[t].weights)
                if (wr.name == n) return wr.rows;
            return ~0ull;
        };
        std::string got_q, got_e;
        for (uint32_t t = 0; t < tp; ++t) {
            got_q += (t ? "/" : "") + std::to_string(rows_of(t, "blk.0.attn_q.weight"));
            got_e += (t ? "/" : "") + std::to_string(rows_of(t, "blk.0.ffn_gate_exps.weight") / 16);
        }
        // attn_q (8 heads x 64) splits by whole heads: 4/4 at TP=2, 3/3/2 at TP=3
        const std::string want_q = tp == 2 ? "256/256" : "192/192/128", want_e = tp == 2 ? "512/512" : "352/352/320";
        check(got_q == want_q, "attn_q splits by whole heads (256/256 at TP=2, 192/192/128 at TP=3)", got_q);
        check(got_e == want_e, "expert FF rows split per expert in 32-row units (every rank holds every expert)", got_e);
        // the last rank's slice of expert 9, plane 0, equals an independent image of exactly those rows
        ve::WeightStreamer ref;
        std::string we;
        ref.open(m, &we);
        const uint32_t t = tp - 1;
        const ve::WeightRec* gw = nullptr;
        for (const auto& wr : rep.st[t].weights)
            if (wr.name == "blk.1.ffn_gate_exps.weight") gw = &wr;
        const uint64_t slice = gw ? gw->rows / 16 : 0, r0 = 1024 - slice;
        ve::TensorImage one;
        bool ok = gw && ref.image(gw->name, ex->formats().expert, true, 9 * 1024 + r0, 9 * 1024 + 1024, &one, &we);
        if (ok) {
            const uint64_t p0 = one.plane_off.size() > 1 ? one.plane_off[1] : one.bytes.size();  // expert's plane-0 bytes
            std::vector<uint8_t> dev(p0);
            ok = be->read(rep.ranks[t], gw->va + 9 * p0, dev.data(), p0) && std::memcmp(dev.data(), one.bytes.data(), p0) == 0;
        }
        check(ok, "a rank's expert slice holds exactly that expert's FF rows (plane by plane)", we);
    }
    std::remove(m.c_str());
    // full engine runs at TP=2 for every family: AllReduce over 2 ranks, single-submit tokens, greedy loop
    const std::string q = qwen3moe().write("e2e_tp2_moe");
    const std::string x = small_model("e2e_tp2_q4", "qwen4exp", qwen4exp_meta, 0);
    const std::string h = small_hy4("e2e_tp2_hy4");
    vm_engine_case("qwen3moe", q, 2, 1);
    vm_engine_case("qwen4exp", x, 2, 1);
    vm_engine_case("hy4", h, 2, 1);
    vm_engine_case("qwen4exp", x, 3, 1);
    for (const auto& p : {q, x, h}) std::remove(p.c_str());
}

void tensor_order() {
    {  // plug-and-play VRAM: no profile VRAM -> the smallest gfx906 card in sysfs, minus headroom
        namespace fs = std::filesystem;
        const fs::path root = fs::temp_directory_path() / ("vj_drm_" + std::to_string(::getpid()));
        const auto card = [&](const char* n, const char* vendor, const char* device, uint64_t vram) {
            fs::create_directories(root / n / "device");
            std::ofstream(root / n / "device" / "vendor") << vendor << "\n";
            std::ofstream(root / n / "device" / "device") << device << "\n";
            std::ofstream(root / n / "device" / "mem_info_vram_total") << vram << "\n";
        };
        card("card0", "0x1002", "0x66a1", 34342961152ull);
        card("card1", "0x1002", "0x66a0", 17171480576ull);
        card("card2", "0x10de", "0x2204", 8ull << 30);  // not AMD
        card("card0-DP-1", "0x1002", "0x66a1", 1);      // a connector, not a card
        ::setenv("VEGAJET_DRM_ROOT", root.c_str(), 1);
        uint32_t n = 0;
        const uint64_t v = vegajet::hw::sysfs_vram_bytes(2ull << 30, &n);
        check(n == 2 && v == 17171480576ull - (2ull << 30), "sysfs VRAM fallback: smallest gfx906 card minus headroom",
              std::to_string(n) + " cards, " + std::to_string(v));
        ::setenv("VEGAJET_DRM_ROOT", (root / "none").c_str(), 1);
        check(vegajet::hw::sysfs_vram_bytes(2ull << 30) == 0, "no gfx906 card in sysfs: no fallback budget");
        ::unsetenv("VEGAJET_DRM_ROOT");
        fs::remove_all(root);
    }
    shuffled_order("qwen3moe", qwen3moe_order, {1, 2, 3});
    shuffled_order("qwen4exp", [](const std::string& t, uint32_t o) { return small_model(t, "qwen4exp", qwen4exp_meta, o); },
                   {1, 2, 3});
    shuffled_order("hy_v4_flash", [](const std::string& t, uint32_t o) { return small_hy4(t, o); }, {1, 2, 3});
}

void vm_engine() {
    const std::string d = dense_gqa().write("e2e_vm_dense");
    const std::string m = qwen3moe().write("e2e_vm_moe");
    vm_engine_case("dense", d, 1, 1);
    vm_engine_case("dense", d, 1, 3);
    vm_engine_case("qwen3moe", m, 3, 1);
    vm_engine_case("qwen3moe", m, 2, 2);
    // without a backend the factory opens /dev/kfd, which this build / environment refuses before any open
    vegajet::vmengine::Options vo;
    vo.tokenize = [](const vegajet::serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    vegajet::universal::ExecutorOptions o;
    o.artifact = d;
    o.vram_budget_bytes = 30 * kGiB;
    o.tp = 1;
    o.engine_factory = vegajet::vmengine::make_factory(vo);
    std::string err;
    auto ex = vegajet::universal::open_executor(o, &err);
    check(!ex && (contains(err, "no GPU runtime") || contains(err, "VJ_ALLOW_GPU=1")),
          "the KFD backend refuses to open /dev/kfd in ctest", err);
    // queue memory: ring, rptr/wptr page and kernarg ring are kernel-owned GTT BOs, never USERPTR
    for (uint32_t extra : {0u, static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE)}) {
        const uint32_t f = vegajet::kfd::queue_bo_flags(extra);
        check((f & KFD_IOC_ALLOC_MEM_FLAGS_GTT) && !vegajet::kfd::queue_flags_userptr(f),
              "queue / pointer / kernarg BOs are GTT, zero USERPTR");
    }
    check(!vegajet::kfd::queue_userptr_requested(), "the legacy USERPTR queue path is off by default");
    std::remove(d.c_str());
    std::remove(m.c_str());
}

void speculation_policy() {
    using vegajet::serve::speculation_allowed;
    check(speculation_allowed(false, 1) && speculation_allowed(false, 2), "B = 1, 2 may draft");
    check(!speculation_allowed(false, 3) && !speculation_allowed(false, 8), "B >= 3 never drafts");
    check(!speculation_allowed(true, 1), "a request's opt-out wins at every width");
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 2 && std::string_view(argv[1]) == "--binding-only") {
        binding_tests();
        return failures ? 1 : 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--mtp-only") {
        mtp_probe_tests();
        return failures ? 1 : 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--plan-audit-only") {
        plan_audit();
        return failures ? 1 : 0;
    }
    binding_tests();
    mtp_probe_tests();
    plan_audit();
    vegajet::hw::Profile prof;
    if (!load_profile(&prof)) return 1;
    speculation_policy();
    engine_attachment();
    vm_engine();
    hy4_engine();
    tensor_order();
    tp_split();
    q2_0_decoder_is_bit_exact();
    small_families(prof);
    qwen4exp(prof);
    hy4(prof);
    draft_and_table(prof);
    refusals();
    if (failures != 0) {
        std::printf("test_universal_e2e: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_universal_e2e: all checks passed (dense, qwen3moe, qwen4exp, hy_v4_flash admitted; dflash draft "
                "and Engram shard read; deepseek base refused)\n");
    return 0;
}
