// SPDX-License-Identifier: AGPL-3.0-only
// RMSNorm gamma absorption through the real VmEngine attach (MockBackend, small HY4-Flash fixture):
//   1. baseline: the full-width attn_norm gamma folds into its projections and the norm op binds no gamma;
//   2. folded representability, atomically: one finite Q8_0 block at the largest finite FP16 scale, under a plausible
//      gamma of 2, cannot be folded (FP16 Inf scale). The whole gamma falls back: its op binds the gamma again and
//      EVERY projection of the component (including ones staged before the failure) holds its exact unfolded image,
//      while an unrelated gamma keeps its fold. Run with the overflow on each projection in turn, so the rollback of
//      an already staged sibling is exercised whatever the upload order is;
//   3. gamma extents: a syntactically valid file whose attn_norm has the wrong cardinality is refused at attach (its
//      unabsorbed kernel could not bind it either) instead of being hidden by clearing the gamma pointer.
// Tensor names appear only to build and inspect the fixture; the engine decides from the dataflow and extents.
#include "core/ggml_types.hpp"
#include "core/gguf_reader.hpp"
#include "core/universal_executor.hpp"
#include "core/vm_engine.hpp"
#include "core/vm_weight_upload.hpp"
#include "models/model_blueprints.hpp"
#include "tests/test_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

namespace bp = vegajet::blueprint;
namespace ve = vegajet::vmengine;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint32_t kF32 = 0, kQ8_0 = 8;

int g_fail = 0;
void check(bool ok, const std::string& what, const std::string& detail = std::string()) {
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
    if (!ok) ++g_fail;
}

void hy4_meta(vjtest::GgufWriter& w) {  // the small HY4-Flash fixture of test_universal_e2e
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
    w.kv_u32(a + "expert_feed_forward_length", 96);
    w.kv_u32(a + "expert_latent_length", 32);
    w.kv_u32(a + "expert_shared_count", 1);
    w.kv_u32(a + "leading_dense_block_count", 1);
    w.kv_u32(a + "expert_gating_func", 2);
    w.kv_bool(a + "expert_weights_norm", true);
    w.kv_f32(a + "expert_weights_scale", 3.997999906539917f);
    w.kv_u32(a + "feed_forward_length", 96);
    w.kv_u32(a + "hyper_connection.count", 4);
    w.kv_arr_i32(a + "ple.layers", {1, 3});
    w.kv_u32(a + "ple.ngram_size", 3);
    w.kv_u32(a + "ple.heads_per_ngram", 2);
    w.kv_u32(a + "embedding_length_per_layer_input", 32);
    const std::vector<int32_t> primes = {11, 13, 17, 19, 23, 29, 31, 37};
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
    for (int32_t t = 0; t < 120; ++t) map.push_back((t * 37) % 101);
    w.kv_arr_i32(a + "engram.token_map", map);
}

uint64_t name_hash(const std::string& n) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : n) h = (h ^ c) * 1099511628211ull;
    return h;
}

// mutate(name, ne, type, data): edit one tensor before it is written (shape, payload)
using Mutate = std::function<void(const std::string&, std::vector<uint64_t>&, uint32_t, std::vector<uint8_t>&)>;

std::string build(const std::string& tag, const Mutate& mutate) {
    vjtest::GgufWriter probe;
    hy4_meta(probe);
    probe.tensor("token_embd.weight", {64, 128}, kF32, std::vector<uint8_t>(size_t(64) * 128 * 4, 0));
    probe.tensor("output.weight", {64, 128}, kF32, std::vector<uint8_t>(size_t(64) * 128 * 4, 0));
    const std::string pp = vjtest::write_temp(probe.build(), tag + "_probe");
    vegajet::GgufFile f;
    std::string err;
    bp::Description d;
    const bool ok = f.open(pp) && bp::describe(f, d, &err);
    std::remove(pp.c_str());
    if (!ok) {
        check(false, "fixture metadata describes", err);
        return {};
    }
    vjtest::GgufWriter w;
    hy4_meta(w);
    const uint32_t hc = d.dims.hc_streams, dm = d.dims.d_model;
    for (const auto& t : d.tensors) {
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
        std::vector<uint8_t> data;
        uint32_t type = kQ8_0;
        if (f32 && !keep_q8) {
            type = kF32;
            data.resize(n * 4);
            for (uint64_t i = 0; i < n; ++i) {
                const float v = 0.001f * float((i * 2654435761ull + seed) % 2001) - 1.0f;
                std::memcpy(&data[i * 4], &v, 4);
            }
        } else {
            uint64_t rows = 1;
            for (size_t i = 1; i < ne.size(); ++i) rows *= ne[i];
            data.resize(vegajet::ggml_row_bytes(kQ8_0, ne[0]) * rows);
            for (size_t blk = 0; blk * 34 < data.size(); ++blk) {
                data[blk * 34] = 0x00;
                data[blk * 34 + 1] = 0x2C;
                for (size_t j = 0; j < 32; ++j)
                    data[blk * 34 + 2 + j] = static_cast<uint8_t>(int8_t(((blk * 32 + j) * 40503u + seed) % 255 - 127));
            }
        }
        if (mutate) mutate(t.name, ne, type, data);
        w.tensor(t.name, ne, type, data);
    }
    return vjtest::write_temp(w.build(), tag);
}

struct Attached {
    std::shared_ptr<ve::MockBackend> be;
    std::unique_ptr<vegajet::universal::Executor> ex;
    const ve::VmEngine* eng = nullptr;
    std::string err;
};

Attached attach(const std::string& path, uint32_t tp) {
    Attached a;
    a.be = std::make_shared<ve::MockBackend>(tp, 32 * kGiB, [](const std::vector<int32_t>&) { return int32_t(0); });
    ve::Options vo;
    vo.tp = tp;
    vo.tokenize = [](const vegajet::serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    vegajet::universal::ExecutorOptions o;
    o.artifact = path;
    o.vram_budget_bytes = 30 * kGiB;
    o.tp = tp;
    o.engine_factory = ve::make_factory(vo, a.be);
    a.ex = vegajet::universal::open_executor(o, &a.err);
    if (a.ex && a.ex->ok()) a.eng = dynamic_cast<const ve::VmEngine*>(a.ex->engine());
    if (a.ex && !a.eng && a.err.empty()) a.err = "no VM engine";
    return a;
}

const ve::WeightRec* rec(const Attached& a, uint32_t t, const std::string& name) {
    for (const auto& w : a.eng->replicas()[0]->st[t].weights)
        if (w.name == name) return &w;
    return nullptr;
}

// The gamma pointer the descriptor of norm op `role` (layer 0, RmsF32) binds on rank t; -1 if the op is not found.
int64_t norm_gamma(const Attached& a, uint32_t t, const std::string& role) {
    const auto& rep = *a.eng->replicas()[0];
    std::vector<vegajet::vm::VjVmOpDesc> prog(a.eng->ops_per_token());
    if (!a.be->read(rep.ranks[t], rep.st[t].programs, prog.data(), prog.size() * sizeof(prog[0]))) return -1;
    size_t i = 0;
    for (const auto& l : a.eng->plan().launches)
        for (size_t k = 0; k < l.ops.size(); ++k, ++i)
            if (l.layer == 0 && l.ops[k] == vegajet::vm::RmsF32 && l.roles[k] == role) return int64_t(prog[i].ptr1);
    return -1;
}

// Device bytes of `name` on rank t vs the unabsorbed image of the same slice rebuilt from the file.
// 1: identical to the unfolded image, 0: differs (folded), -1: not comparable.
int unfolded(const Attached& a, ve::WeightStreamer& ref, uint32_t t, const std::string& name) {
    const ve::WeightRec* w = rec(a, t, name);
    if (!w || !w->image_bytes) return -1;
    const uint64_t c0 = w->split == 2 ? w->col0 : 0, c1 = w->split == 2 ? w->col0 + w->cols : 0;
    ve::TensorImage img;
    std::string ie;
    if (!ref.image(name, a.ex->formats().dense, true, w->row0, w->row0 + w->rows, &img, &ie, c0, c1)) return -1;
    if (img.bytes.size() != w->image_bytes) return -1;
    std::vector<uint8_t> dev(img.bytes.size());
    if (!a.be->read(a.eng->replicas()[0]->ranks[t], w->va, dev.data(), dev.size())) return -1;
    return dev == img.bytes ? 1 : 0;
}

const std::string kNorm = "blk.0.attn_norm.weight";
const std::vector<std::string> kComponent = {"blk.0.attn_q_a.weight", "blk.0.attn_gate.weight"};  // row-order preserving
const std::string kOther = "blk.0.attn_q_b.weight";  // folded with a different gamma (attn_q_a_norm)

void baseline(const std::string& path, uint32_t tp, ve::WeightStreamer& ref) {
    const auto a = attach(path, tp);
    const std::string tag = "baseline TP=" + std::to_string(tp);
    check(a.eng != nullptr, tag + ": attaches", a.err);
    if (!a.eng) return;
    for (uint32_t t = 0; t < tp; ++t) {
        check(norm_gamma(a, t, "attn_norm.weight") == 0, tag + " rank " + std::to_string(t) + ": attn_norm absorbed (no gamma bound)");
        for (const auto& n : kComponent)
            check(unfolded(a, ref, t, n) == 0, tag + " rank " + std::to_string(t) + ": " + n + " holds a folded image");
        check(unfolded(a, ref, t, kOther) == 0, tag + " rank " + std::to_string(t) + ": " + kOther + " holds a folded image");
    }
}

void overflow(const std::string& victim, uint32_t tp) {
    const std::string path = build("absorb_engine_overflow", [&](const std::string& name, std::vector<uint64_t>&, uint32_t type,
                                                                 std::vector<uint8_t>& data) {
        if (name == victim && type == kQ8_0) {  // block 0: largest finite FP16 scale, codes 127 (still a valid file)
            data[0] = 0xff;
            data[1] = 0x7b;
            for (size_t j = 0; j < 32; ++j) data[2 + j] = 127;
        }
        if (name == kNorm && type == kF32)  // gamma 2 over the first block's columns: finite, inside the plausibility bound
            for (size_t c = 0; c < 32; ++c) {
                const float two = 2.0f;
                std::memcpy(&data[c * 4], &two, 4);
            }
    });
    ve::WeightStreamer ref;
    std::string we;
    check(ref.open(path, &we), "reference streamer opens", we);
    const auto a = attach(path, tp);
    const std::string tag = "overflow in " + victim + " TP=" + std::to_string(tp);
    check(a.eng != nullptr, tag + ": attaches (the gamma falls back, no attach failure)", a.err);
    if (a.eng) {
        const ve::WeightRec* g = rec(a, 0, kNorm);
        for (uint32_t t = 0; t < tp; ++t) {
            const std::string rt = tag + " rank " + std::to_string(t);
            const int64_t gp = norm_gamma(a, t, "attn_norm.weight");
            check(g && gp > 0 && uint64_t(gp) == rec(a, t, kNorm)->va, rt + ": attn_norm binds its gamma again");
            for (const auto& n : kComponent)
                check(unfolded(a, ref, t, n) == 1, rt + ": " + n + " holds its exact unfolded image (whole component)");
            check(unfolded(a, ref, t, kOther) == 0, rt + ": the unrelated gamma keeps its fold (" + kOther + ")");
        }
    }
    std::remove(path.c_str());
}

void wrong_cardinality() {
    const std::string path = build("absorb_engine_extent", [&](const std::string& name, std::vector<uint64_t>& ne, uint32_t type,
                                                               std::vector<uint8_t>& data) {
        if (name == kNorm && type == kF32) {  // a valid F32 vector of the wrong length: half the model width
            ne = {ne[0] / 2};
            data.resize(data.size() / 2);
        }
    });
    for (uint32_t tp : {1u, 3u}) {
        const auto a = attach(path, tp);
        check(a.eng == nullptr && !a.err.empty(), "wrong attn_norm cardinality is refused at attach, TP=" + std::to_string(tp),
              a.err);
    }
    ::setenv("VEGAJET_NO_RMSNORM_ABSORB", "1", 1);
    const auto off = attach(path, 1);
    ::unsetenv("VEGAJET_NO_RMSNORM_ABSORB");
    std::printf("info wrong cardinality with VEGAJET_NO_RMSNORM_ABSORB=1: %s%s\n", off.eng ? "attaches" : "refused: ",
                off.eng ? "" : off.err.c_str());
    std::remove(path.c_str());
}

}  // namespace

int main() {
    if (std::getenv("VEGAJET_NO_RMSNORM_ABSORB")) {
        std::printf("test_rmsnorm_absorb_engine: gamma absorption disabled by the environment; skipped\n");
        return 77;
    }
    const std::string path = build("absorb_engine_base", nullptr);
    ve::WeightStreamer ref;
    std::string we;
    check(!path.empty() && ref.open(path, &we), "baseline fixture and reference streamer", we);
    for (uint32_t tp : {1u, 3u}) baseline(path, tp, ref);
    std::remove(path.c_str());
    for (const auto& victim : kComponent)
        for (uint32_t tp : {1u, 3u}) overflow(victim, tp);
    wrong_cardinality();
    if (g_fail) {
        std::printf("test_rmsnorm_absorb_engine: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_rmsnorm_absorb_engine: all checks passed\n");
    return 0;
}
