// SPDX-License-Identifier: AGPL-3.0-only
// RMSNorm gamma absorption into sub-4-bit routed experts (VJ_Q3_DOT8 / VJ_Q2_DOT8), through the real VmEngine attach
// (MockBackend, TP=3, small standard-MoE fixture). The sub-4 tiers are selected by the real format gate under a
// pinned per-GPU budget, and the real planner folds the FFN norm into the router and both row-split expert inputs.
//   1. reachability: in the baseline the norm of every layer is absorbed and the expert images on every rank are
//      folded (so the overflow arm below exercises a fold the planner actually selects);
//   2. late non-replicated slice: one finite Q8_0 block in the LAST rank's rows of the LAST expert has an affine range
//      that is representable unfolded but not after a plausible gamma of 4. Ranks 0 and 1 of that tensor fold; rank 2
//      cannot (the sub-4 packer's typed metadata-range condition). The whole gamma falls back: its norm op binds the
//      gamma again on every rank and EVERY tensor of the component, including siblings staged before the failure,
//      holds its exact unfolded bytes on every rank, while the other layer's independent fold is kept. Run with the
//      victim staged second (gate) and last (up) of the component;
//   3. fatal stays fatal: a block whose affine range is not representable even unfolded refuses the attach (no
//      silent fallback), and malformed geometry is never reported as a fold failure.
// Tensor names appear only to build and inspect the fixture; the engine decides from the dataflow and extents.
#include "core/ggml_types.hpp"
#include "core/rmsnorm_absorb.hpp"
#include "core/universal_executor.hpp"
#include "core/vm_engine.hpp"
#include "core/vm_weight_upload.hpp"
#include "tests/test_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace ve = vegajet::vmengine;
namespace q = vegajet::quant;
constexpr uint32_t kTp = 3, kF32 = 0, kQ8_0 = 8;
constexpr uint64_t D = 256, V = 256, FF = 384, NE = 8, kLayers = 2;

int g_fail = 0;
void check(bool ok, const std::string& what, const std::string& detail = std::string()) {
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
    if (!ok) ++g_fail;
}

uint64_t name_hash(const std::string& n) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : n) h = (h ^ c) * 1099511628211ull;
    return h;
}

using Mutate = std::function<void(const std::string&, std::vector<uint8_t>&)>;

void tensor(vjtest::GgufWriter& w, const Mutate& mutate, const std::string& n, std::vector<uint64_t> ne, uint32_t type) {
    uint64_t rows = 1;
    for (size_t i = 1; i < ne.size(); ++i) rows *= ne[i];
    std::vector<uint8_t> d;
    const uint64_t s = name_hash(n);
    if (type == kF32) {
        d.resize(ne[0] * rows * 4);
        for (uint64_t i = 0; i < ne[0] * rows; ++i) {
            const float v = 0.5f + 0.001f * float((i * 2654435761ull + s) % 1001);
            std::memcpy(&d[i * 4], &v, 4);
        }
    } else {
        d.resize(vegajet::ggml_row_bytes(kQ8_0, ne[0]) * rows);
        for (size_t b = 0; b * 34 < d.size(); ++b) {
            d[b * 34] = 0x00;
            d[b * 34 + 1] = 0x2C;  // fp16 0.0625
            for (size_t j = 0; j < 32; ++j) d[b * 34 + 2 + j] = uint8_t(int8_t(((b * 32 + j) * 40503u + s) % 255 - 127));
        }
    }
    if (mutate) mutate(n, d);
    w.tensor(n, ne, type, d);
}

std::string build(const std::string& tag, const Mutate& mutate) {
    vjtest::GgufWriter w;
    const std::string a = "qwen3moe.";
    w.kv_str("general.architecture", "qwen3moe");
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "qwen2");
    w.kv_u32(a + "embedding_length", D);
    w.kv_u32(a + "block_count", kLayers);
    w.kv_u32(a + "attention.head_count", 4);
    w.kv_u32(a + "attention.head_count_kv", 1);
    w.kv_u32(a + "attention.key_length", 64);
    w.kv_u32(a + "expert_count", NE);
    w.kv_u32(a + "expert_used_count", 2);
    w.kv_u32(a + "expert_feed_forward_length", FF);
    tensor(w, mutate, "token_embd.weight", {D, V}, kQ8_0);
    tensor(w, mutate, "output_norm.weight", {D}, kF32);
    tensor(w, mutate, "output.weight", {D, V}, kQ8_0);
    for (uint64_t L = 0; L < kLayers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        tensor(w, mutate, p + "attn_norm.weight", {D}, kF32);
        tensor(w, mutate, p + "ffn_norm.weight", {D}, kF32);
        tensor(w, mutate, p + "attn_q.weight", {D, 256}, kQ8_0);
        tensor(w, mutate, p + "attn_k.weight", {D, 64}, kQ8_0);
        tensor(w, mutate, p + "attn_v.weight", {D, 64}, kQ8_0);
        tensor(w, mutate, p + "attn_output.weight", {256, D}, kQ8_0);
        tensor(w, mutate, p + "attn_q_norm.weight", {64}, kF32);
        tensor(w, mutate, p + "attn_k_norm.weight", {64}, kF32);
        tensor(w, mutate, p + "ffn_gate_inp.weight", {D, NE}, kF32);
        tensor(w, mutate, p + "ffn_gate_exps.weight", {D, FF, NE}, kQ8_0);
        tensor(w, mutate, p + "ffn_up_exps.weight", {D, FF, NE}, kQ8_0);
        tensor(w, mutate, p + "ffn_down_exps.weight", {FF, D, NE}, kQ8_0);
    }
    return vjtest::write_temp(w.build(), tag);
}

vegajet::universal::ExecutorOptions options(const std::string& path, uint64_t budget) {
    vegajet::universal::ExecutorOptions o;
    o.artifact = path;
    o.tp = kTp;
    o.vram_budget_bytes = budget;
    o.policy.allow_lossy_requant = true;  // Q8_0 experts: the sub-4 tiers are taken only under budget pressure
    return o;
}

// The largest per-GPU budget (KiB steps) at which the real format gate settles the experts at `want`.
uint64_t budget_for(const std::string& path, q::NativeFormat want) {
    for (uint64_t kib = 4096; kib >= 64; kib -= 16) {
        std::string err;
        const auto ex = vegajet::universal::open_executor(options(path, kib << 10), &err);
        if (ex && ex->ok() && ex->formats().expert == want) return kib << 10;
    }
    return 0;
}

struct Attached {
    std::shared_ptr<ve::MockBackend> be;
    std::unique_ptr<vegajet::universal::Executor> ex;
    const ve::VmEngine* eng = nullptr;
    std::string err;
};

Attached attach(const std::string& path, uint64_t budget) {
    Attached a;
    a.be = std::make_shared<ve::MockBackend>(kTp, 32ull << 30, [](const std::vector<int32_t>&) { return int32_t(0); });
    ve::Options vo;
    vo.tp = kTp;
    vo.tokenize = [](const vegajet::serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    auto o = options(path, budget);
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

// Every RmsF32 / ArResRmsQ8 descriptor of `role` in `layer` on rank t: 1 if all bind `va` (non-zero), 0 if all bind
// none (absorbed), -1 otherwise (mixed, another pointer, or no such op).
int norm_binding(const Attached& a, uint32_t t, int32_t layer, const std::string& role, uint64_t va) {
    const auto& rep = *a.eng->replicas()[0];
    std::vector<vegajet::vm::VjVmOpDesc> prog(a.eng->ops_per_token());
    if (!a.be->read(rep.ranks[t], rep.st[t].programs, prog.data(), prog.size() * sizeof(prog[0]))) return -1;
    size_t i = 0, bound = 0, none = 0, n = 0;
    for (const auto& l : a.eng->plan().launches)
        for (size_t k = 0; k < l.ops.size(); ++k, ++i) {
            if (l.layer != layer || l.roles[k] != role) continue;
            uint64_t g = 0;
            if (l.ops[k] == vegajet::vm::RmsF32) g = prog[i].ptr1;
            else if (l.ops[k] == vegajet::vm::ArResRmsQ8) g = prog[i].ptr2;
            else continue;
            ++n;
            bound += g == va;
            none += g == 0;
        }
    if (!n) return -1;
    if (va == 0) return none == n ? 0 : -1;
    return bound == n ? 1 : none == n ? 0 : -1;
}

// Device bytes of `name` on rank t vs the unabsorbed image of the same rank slice rebuilt from the file.
// 1: identical to the unfolded image, 0: differs (folded), -1: not comparable.
int unfolded(const Attached& a, ve::WeightStreamer& ref, uint32_t t, const std::string& name) {
    const ve::WeightRec* w = rec(a, t, name);
    const vegajet::GgufTensorInfo* gi = ref.find(name);
    if (!w || !w->image_bytes || !gi) return -1;
    ve::TensorImage img;
    std::string ie;
    const uint64_t c0 = w->split == 2 ? w->col0 : 0, c1 = w->split == 2 ? w->col0 + w->cols : 0;
    bool ok;
    if (w->experts > 1) {
        ok = ref.image_experts(name, a.ex->formats().expert, w->experts, gi->ne[1], w->row0, w->row0 + w->rows / w->experts,
                               &img, &ie, 1, c0, c1);
    } else {
        ok = ref.image(name, a.ex->formats().dense, true, w->row0, w->row0 + w->rows, &img, &ie, c0, c1);
        if (ok && img.bytes.size() != w->image_bytes)  // an FP32 GEMV operand
            ok = ref.image(name, a.ex->formats().dense, false, w->row0, w->row0 + w->rows, &img, &ie);
    }
    if (!ok || img.bytes.size() != w->image_bytes) return -1;
    std::vector<uint8_t> dev(img.bytes.size());
    if (!a.be->read(a.eng->replicas()[0]->ranks[t], w->va, dev.data(), dev.size())) return -1;
    return dev == img.bytes ? 1 : 0;
}

std::string L(uint64_t l, const char* rel) { return "blk." + std::to_string(l) + "." + rel; }
const std::vector<const char*> kComponent = {"ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight"};
constexpr uint64_t kVictimLayer = 1, kKeptLayer = 0;

// Last Q8_0 block of the last row of the last expert (in the last rank's rows): FP16 scale 0x<scale_hi>00, codes +-127.
// Its gamma columns are the last 32 of ffn_norm.
Mutate overflow_mutation(const std::string& victim, uint8_t scale_hi, bool gamma4) {
    return [=](const std::string& name, std::vector<uint8_t>& d) {
        if (name == L(kVictimLayer, victim.c_str())) {
            const size_t b = d.size() - 34;
            d[b] = 0x00;
            d[b + 1] = scale_hi;
            for (size_t j = 0; j < 32; ++j) d[b + 2 + j] = uint8_t(int8_t(j & 1 ? -127 : 127));
        }
        if (gamma4 && name == L(kVictimLayer, "ffn_norm.weight"))
            for (size_t c = D - 32; c < D; ++c) {
                const float four = 4.0f;  // finite, inside the plausibility bound
                std::memcpy(&d[c * 4], &four, 4);
            }
    };
}

void baseline(q::NativeFormat fmt, std::vector<uint64_t>* uploaded) {
    const std::string path = build("absorb_sub4_base", nullptr);
    const uint64_t budget = budget_for(path, fmt);
    const std::string tag = std::string("baseline ") + q::native_format_name(fmt);
    check(budget != 0, tag + ": the format gate selects it under a pinned budget");
    ve::WeightStreamer ref;
    std::string we;
    check(ref.open(path, &we), tag + ": reference streamer", we);
    const auto a = attach(path, budget);
    check(a.eng != nullptr && a.ex->formats().expert == fmt, tag + ": attaches at TP=3", a.err);
    if (a.eng) {
        for (uint32_t t = 0; t < kTp; ++t) {
            const std::string rt = tag + " rank " + std::to_string(t);
            uploaded->push_back(a.eng->replicas()[0]->st[t].uploaded_bytes);
            for (uint64_t l = 0; l < kLayers; ++l) {
                check(norm_binding(a, t, int32_t(l), "ffn_norm.weight", 0) == 0, rt + ": " + L(l, "ffn_norm.weight") + " absorbed");
                for (const char* c : kComponent)
                    check(unfolded(a, ref, t, L(l, c)) == 0, rt + ": " + L(l, c) + " holds a folded image");
            }
            const ve::WeightRec* v = rec(a, t, L(kVictimLayer, "ffn_up_exps.weight"));
            check(v && v->split == 1 && v->experts == NE && v->rows / NE < FF, rt + ": expert inputs are row-split (non-replicated)");
        }
    }
    std::remove(path.c_str());
}

void late_slice(q::NativeFormat fmt, const std::string& victim, const std::vector<uint64_t>& uploaded) {
    // fp16 512: range 254*512 -> d = 43349 (Q2) / 18578 (Q3) unfolded; x4 overflows FP16 for both.
    const std::string path = build("absorb_sub4_late", overflow_mutation(victim, 0x60, true));
    const std::string tag = "late-slice overflow in " + L(kVictimLayer, victim.c_str()) + " " + q::native_format_name(fmt);
    ve::WeightStreamer ref;
    std::string we;
    check(ref.open(path, &we), tag + ": reference streamer", we);
    // The slice-level contract the engine relies on, for this exact fixture.
    {
        const std::string vn = L(kVictimLayer, victim.c_str());
        std::vector<float> gamma(D);
        ve::TensorImage g;
        std::string e;
        check(ref.image(L(kVictimLayer, "ffn_norm.weight"), q::NativeFormat::VJ_Q8_DP4A, false, 0, 1, &g, &e) &&
                  g.bytes.size() == D * 4, tag + ": gamma readable", e);
        std::memcpy(gamma.data(), g.bytes.data(), D * 4);
        const uint64_t per = FF / kTp;
        for (uint32_t t = 0; t < kTp; ++t) {
            ve::TensorImage plain, fold;
            std::string pe, fe;
            const bool p = ref.image_experts(vn, fmt, NE, FF, t * per, (t + 1) * per, &plain, &pe, 1);
            const bool f = ref.image_experts(vn, fmt, NE, FF, t * per, (t + 1) * per, &fold, &fe, 1, 0, 0, gamma.data(), D);
            check(p, tag + " slice " + std::to_string(t) + ": unfolded image is representable", pe);
            if (t + 1 < kTp) check(f, tag + " slice " + std::to_string(t) + ": folds", fe);
            else check(!f && vegajet::rmsnorm_absorb::is_fold_not_representable(fe),
                       tag + " slice " + std::to_string(t) + ": folded image refused with the fold marker", fe);
        }
    }
    const uint64_t budget = budget_for(path, fmt);
    const auto a = attach(path, budget);
    check(a.eng != nullptr && a.ex->formats().expert == fmt, tag + ": attaches (the gamma falls back, no attach failure)", a.err);
    if (a.eng) {
        for (uint32_t t = 0; t < kTp; ++t) {
            const std::string rt = tag + " rank " + std::to_string(t);
            const ve::WeightRec* n = rec(a, t, L(kVictimLayer, "ffn_norm.weight"));
            check(n && n->va && norm_binding(a, t, int32_t(kVictimLayer), "ffn_norm.weight", n->va) == 1,
                  rt + ": " + L(kVictimLayer, "ffn_norm.weight") + " binds its gamma again");
            for (const char* c : kComponent)
                check(unfolded(a, ref, t, L(kVictimLayer, c)) == 1, rt + ": " + L(kVictimLayer, c) + " holds its exact unfolded image");
            check(norm_binding(a, t, int32_t(kKeptLayer), "ffn_norm.weight", 0) == 0,
                  rt + ": the independent " + L(kKeptLayer, "ffn_norm.weight") + " stays absorbed");
            for (const char* c : kComponent)
                check(unfolded(a, ref, t, L(kKeptLayer, c)) == 0, rt + ": " + L(kKeptLayer, c) + " keeps its fold");
            check(t < uploaded.size() && a.eng->replicas()[0]->st[t].uploaded_bytes == uploaded[t],
                  rt + ": restaged images are counted once (uploaded bytes equal the baseline)");
        }
    }
    std::remove(path.c_str());
}

void fatal_controls(q::NativeFormat fmt) {
    const std::string tag = std::string("fatal control ") + q::native_format_name(fmt);
    // fp16 8192: range 254*8192 / 3 or / 7 exceeds FP16 even without a fold -> the attach must fail, never fall back.
    const std::string path = build("absorb_sub4_fatal", overflow_mutation("ffn_up_exps.weight", 0x70, false));
    const uint64_t budget = budget_for(path, fmt);
    const auto a = attach(path, budget);
    check(a.eng == nullptr && a.err.find("sub4 affine metadata exceeds fp16 range") != std::string::npos &&
              !vegajet::rmsnorm_absorb::is_fold_not_representable(a.err),
          tag + ": unfolded affine overflow refuses the attach (fatal, unmarked)", a.err);
    std::remove(path.c_str());
    // Malformed geometry (96 columns: not a whole affine group) under a fold is never reported as a fold failure.
    vjtest::GgufWriter gg;
    std::vector<float> x(96 * 2, 1.0f), gamma(96, 2.0f);
    std::vector<uint8_t> data(x.size() * 4);
    std::memcpy(data.data(), x.data(), data.size());
    gg.tensor("W", {96, 2, 1}, kF32, data);
    const std::string wp = vjtest::write_temp(gg.build(), "absorb_sub4_geom");
    ve::WeightStreamer ws;
    std::string err;
    check(ws.open(wp, &err), tag + ": geometry probe opens", err);
    ve::TensorImage img;
    const bool ok = ws.image_experts("W", fmt, 1, 2, 0, 2, &img, &err, 1, 0, 0, gamma.data(), 96);
    check(!ok && !err.empty() && !vegajet::rmsnorm_absorb::is_fold_not_representable(err),
          tag + ": malformed geometry under a fold stays an unmarked error", err);
    std::remove(wp.c_str());
}

}  // namespace

int main() {
    if (std::getenv("VEGAJET_NO_RMSNORM_ABSORB")) {
        std::printf("test_rmsnorm_absorb_sub4_tp3: gamma absorption disabled by the environment; skipped\n");
        return 77;
    }
    for (const auto fmt : {q::NativeFormat::VJ_Q3_DOT8, q::NativeFormat::VJ_Q2_DOT8}) {
        std::vector<uint64_t> uploaded;
        baseline(fmt, &uploaded);
        for (const char* victim : {"ffn_gate_exps.weight", "ffn_up_exps.weight"}) late_slice(fmt, victim, uploaded);
        fatal_controls(fmt);
    }
    if (g_fail) {
        std::printf("test_rmsnorm_absorb_sub4_tp3: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_rmsnorm_absorb_sub4_tp3: all checks passed\n");
    return 0;
}
