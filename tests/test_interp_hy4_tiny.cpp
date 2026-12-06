// SPDX-License-Identifier: AGPL-3.0-only
// hy_v4_flash end to end on the CPU against llama.cpp: the universal VM engine runs the core/vm_lower_hy4 plan
// through InterpBackend on a tiny synthetic hy_v4_flash GGUF (every Hy4-flash layer kind: MLA full + indexer, MLA
// sliding window, dense FFN, latent MoE with clamped SwiGLU, Engram, iHC), and its greedy tokens are compared
// with llama.cpp's on the same file (golden JSON from golden_gen / golden_margin). TP=3 must reproduce TP=1.
// Opt-in: VJ_HY4_TINY=<gguf> VJ_HY4_TINY_GOLDEN=<json>[:<json>...]; without them the test reports SKIP (rc 77).
// VJ_TOPK_DUMP=1 prints the engine's per-step top-5 for comparison with golden_margin's MARGIN lines.
#include "core/server.hpp"
#include "core/universal_executor.hpp"
#include "core/vm_engine.hpp"
#include "core/vm_interp_backend.hpp"
#include "core/vm_interp.hpp"
#include "ops/kernels/vj_vm_desc.hpp"

#include <cmath>
#include "tests/test_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace ve = vegajet::vmengine;
constexpr uint64_t kGiB = 1ull << 30;
int failures = 0;

void check(bool ok, const std::string& what, const std::string& detail = "") {
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
    if (!ok) ++failures;
}

// The integer array after "key": in a golden JSON (flat, no nesting inside the array).
std::vector<int32_t> json_ints(const std::string& j, const std::string& key) {
    std::vector<int32_t> v;
    const size_t k = j.find("\"" + key + "\"");
    if (k == std::string::npos) return v;
    const size_t a = j.find('[', k), b = j.find(']', a);
    if (a == std::string::npos || b == std::string::npos) return v;
    std::stringstream ss(j.substr(a + 1, b - a - 1));
    std::string tok;
    while (std::getline(ss, tok, ',')) v.push_back(static_cast<int32_t>(std::stol(tok)));
    return v;
}

struct Run {
    std::vector<int32_t> tokens;
    std::vector<float> logits;
    std::vector<std::vector<std::pair<int32_t, float>>> top;  // per generated step: the engine's top-2 (id, logit)
    struct Q8 {  // one rank-0 single-row QuantizeF32: its input and its codes
        std::vector<float> x;
        std::vector<int8_t> q;
    };
    std::vector<Q8> q8;
    std::string error;
};

// Top-2 (id, logit) of a logit row.
std::vector<std::pair<int32_t, float>> top2(const std::vector<float>& l) {
    std::pair<int32_t, float> a{-1, -1e30f}, b{-1, -1e30f};
    for (size_t i = 0; i < l.size(); ++i) {
        if (l[i] > a.second) b = a, a = {int32_t(i), l[i]};
        else if (l[i] > b.second) b = {int32_t(i), l[i]};
    }
    return {a, b};
}

// golden_margin's stderr log next to the JSON (x.json -> x.log): "MARGIN step k: id:logit id:logit ...". Per step,
// the reference's top-2. Empty when the log is missing (the comparison is then strict).
std::vector<std::vector<std::pair<int32_t, float>>> golden_margins(const std::string& json_path) {
    std::vector<std::vector<std::pair<int32_t, float>>> out;
    const auto dot = json_path.rfind(".json");
    if (dot == std::string::npos) return out;
    std::ifstream in(json_path.substr(0, dot) + ".log");
    std::string line;
    while (std::getline(in, line)) {
        const auto at = line.find("MARGIN step ");
        if (at == std::string::npos) continue;
        std::stringstream ls(line.substr(line.find(':', at) + 1));
        std::vector<std::pair<int32_t, float>> row;
        std::string tok;
        while (ls >> tok && row.size() < 2) {
            const auto c = tok.find(':');
            if (c == std::string::npos) break;
            row.push_back({std::stoi(tok.substr(0, c)), std::stof(tok.substr(c + 1))});
        }
        out.push_back(row);
    }
    return out;
}

// A greedy divergence at one step is accepted only as a near-tie swap: the reference's top-2 gap is under `tie`, and
// the engine picked the reference's runner-up. Synthetic random-weight models have top-2 gaps of 0.01-0.05 everywhere, so
// any legitimate precision difference (llama.cpp rounds the absorbed query and the latent output to Q8 and the FA
// query to F16; the engine keeps them FP32; TP changes the reduction order ahead of a Q8 rounding) flips some step.
// Everything before the swap must match exactly; nothing after it is compared (the contexts differ).
// Why two runs of the same engine diverge: walk their rank-0 quantisations in order, skipping pairs of different
// width (a TP-sliced vector), to the first pair whose Q8 codes differ. It is a rounding-boundary flip -- the legitimate
// consequence of TP reordering a reduction ahead of a Q8 rounding -- when the inputs there agree to 1e-4 of the
// vector's magnitude and every differing code moves by one level. A sharding bug shows up as inputs that disagree.
bool boundary_flip(const std::vector<Run::Q8>& a, const std::vector<Run::Q8>& b, std::string* why) {
    for (size_t k = 0; k < std::min(a.size(), b.size()); ++k) {
        if (a[k].q.size() != b[k].q.size() || a[k].q == b[k].q) continue;
        float mag = 0, dx = 0;
        int dq = 0, flips = 0;
        for (size_t j = 0; j < a[k].x.size(); ++j) {
            mag = std::max(mag, std::abs(a[k].x[j]));
            dx = std::max(dx, std::abs(a[k].x[j] - b[k].x[j]));
            const int d = std::abs(int(a[k].q[j]) - int(b[k].q[j]));
            dq = std::max(dq, d);
            flips += d != 0;
        }
        *why = "first differing Q8 vector #" + std::to_string(k) + " (width " + std::to_string(a[k].q.size()) +
               "): input max |d| " + std::to_string(dx) + " of magnitude " + std::to_string(mag) + ", " +
               std::to_string(flips) + " code(s) differ by at most " + std::to_string(dq);
        return dx <= 1e-4f * std::max(mag, 1e-30f) && dq == 1;
    }
    *why = "no differing Q8 vector";
    return false;
}

bool near_tie_swap(const std::vector<std::pair<int32_t, float>>& ref, const std::vector<std::pair<int32_t, float>>& got,
                   float tie, std::string* why) {
    if (ref.size() < 2 || got.size() < 2) return false;
    const float gap = ref[0].second - ref[1].second;
    *why = "reference top-2 " + std::to_string(ref[0].first) + ":" + std::to_string(ref[0].second) + " " +
           std::to_string(ref[1].first) + ":" + std::to_string(ref[1].second) + " (gap " + std::to_string(gap) +
           "), engine top-2 " + std::to_string(got[0].first) + ":" + std::to_string(got[0].second) + " " +
           std::to_string(got[1].first) + ":" + std::to_string(got[1].second);
    return gap < tie && got[0].first == ref[1].first;  // the engine took the reference's runner-up
}

Run engine_run(const std::string& path, uint32_t tp, const std::vector<int32_t>& prompt, uint32_t n_gen) {
    Run run;
    auto be = std::make_shared<ve::InterpBackend>(tp, 4 * kGiB);
    auto q8 = std::make_shared<std::vector<Run::Q8>>();
    {  // record every rank-0 single-row quantisation (input + codes) for the TP divergence analysis in main()
        namespace vm = vegajet::vm;
        ve::InterpBackend* bp = be.get();
        be->trace = [bp, q8](uint32_t rank, size_t, const vm::VjVmOpDesc& d) {
            if (rank || d.opcode != vm::QuantizeF32 || d.rows != 1 || (d.flags & vm::Sub4Activation)) return;
            const auto* x = reinterpret_cast<const float*>(bp->memory().raw(d.ptr0, 4ull * d.cols));
            const auto* q = reinterpret_cast<const int8_t*>(bp->memory().raw(d.ptr1, d.cols));
            q8->push_back({std::vector<float>(x, x + d.cols), std::vector<int8_t>(q, q + d.cols)});
        };
    }
    if (std::getenv("VJ_HY4_TRACE")) {  // the Engram gate [hc + 1] after every EngramGate (rank 0), for llama-eval-callback
        namespace vm = vegajet::vm;
        ve::InterpBackend* bp = be.get();
        be->trace = [bp](uint32_t rank, size_t i, const vm::VjVmOpDesc& d) {
            if (std::getenv("VJ_HY4_TRACE")[0] == '4') {  // Q8 codes of every quantised vector (rank 0): FNV hash
                if (rank || d.opcode != vm::QuantizeF32 || d.rows != 1) return;
                const auto* q = reinterpret_cast<const int8_t*>(bp->memory().raw(d.ptr1, d.cols));
                const auto* x = reinterpret_cast<const float*>(bp->memory().raw(d.ptr0, 4ull * d.cols));
                uint64_t h = 1469598103934665603ull;
                for (uint32_t j = 0; j < d.cols; ++j) h = (h ^ uint8_t(q[j])) * 1099511628211ull;
                std::printf("  op %4zu Q8 n %u hash %016llx x0 %.7f\n", i, d.cols, (unsigned long long)h, x[0]);
                return;
            }
            if (rank && !(std::getenv("VJ_HY4_TRACE")[0] == '3' && (d.opcode == vm::MoeExpertCombine ||
                                                                 d.opcode == vm::ResidualAddF32 || d.opcode == vm::ArTile)))
                return;
            const auto sum = [bp](uint64_t va, uint64_t n) {
                const float* x = reinterpret_cast<const float*>(bp->memory().raw(va, n * 4));
                double s = 0, a = 0;
                for (uint64_t j = 0; j < n; ++j) s += x[j], a += std::abs(x[j]);
                std::printf(" n %llu sum %.5f abs %.5f x0 %.5f", (unsigned long long)n, s, a, x[0]);
            };
            if (std::getenv("VJ_HY4_TRACE")[0] == '3' && (d.opcode == vm::MoeExpertCombine || d.opcode == vm::ResidualAddF32)) {
                std::printf("  r%u op %4zu %-16s", rank, i, vegajet::vminterp::opcode_name(d.opcode));
                sum(d.opcode == vm::MoeExpertCombine ? d.ptr3 : d.ptr2, d.cols);
                std::printf("\n");
                return;
            }
            if (std::getenv("VJ_HY4_TRACE")[0] >= '2' && (d.opcode == vm::HcPost || d.opcode == vm::RmsF32 ||
                                                          d.opcode == vm::LatentAttention || d.opcode == vm::MoeExpertCombine)) {
                std::printf("  op %4zu %-16s", i, vegajet::vminterp::opcode_name(d.opcode));
                if (d.opcode == vm::HcPost) sum(d.ptr0, uint64_t(d.rows) * d.cols);
                else if (d.opcode == vm::RmsF32) sum(d.ptr2, d.cols);
                else if (d.opcode == vm::MoeExpertCombine) sum(d.ptr3, d.cols);
                std::printf("\n");
                return;
            }
            if (d.opcode != vm::EngramGate) return;
            const auto* ed = reinterpret_cast<const vm::EngramDesc*>(bp->memory().raw(d.ptr0, sizeof(vm::EngramDesc)));
            const float* g = reinterpret_cast<const float*>(bp->memory().raw(ed->gate, 4ull * (ed->hc + 1)));
            std::printf("  op %4zu EngramGate", i);
            for (uint32_t c = 0; c <= ed->hc; ++c) std::printf(" %.4f", g[c]);
            std::printf("\n");
        };
    }
    auto rec = std::make_shared<std::vector<int32_t>>();
    struct Tap {
        ve::InterpBackend* be = nullptr;
        uint64_t va = 0, n = 0;
        std::vector<std::vector<std::pair<int32_t, float>>> top;
    };
    auto tap = std::make_shared<Tap>();
    ve::Options vo;
    vo.tp = tp;
    vo.dp = 1;
    vo.ctx = 64;
    vo.tokenize = [&prompt](const vegajet::serve::GenerateRequest&) { return prompt; };
    vo.detokenize = [rec, tap](int32_t t) {  // called once per generated token, with that step's logits still live
        rec->push_back(t);
        if (tap->be && tap->va) {
            std::vector<float> l(tap->n);
            if (tap->be->download(0, l.data(), tap->va, l.size() * 4, nullptr)) tap->top.push_back(top2(l));
        }
        return std::string();
    };
    vegajet::universal::ExecutorOptions o;
    o.artifact = path;
    o.vram_budget_bytes = 16 * kGiB;
    o.tp = tp;
    o.ctx = 64;
    o.engine_factory = ve::make_factory(vo, be);
    std::string err;
    auto ex = vegajet::universal::open_executor(o, &err);
    if (!ex || !ex->ok() || !ex->engine()) {
        run.error = "open_executor: " + err + (ex && !ex->ok() ? " (" + ex->refusal().describe() + ")" : "");
        return run;
    }
    const auto* eng = dynamic_cast<const ve::VmEngine*>(ex->engine());
    if (!eng) {
        run.error = "the attached engine is not a VmEngine";
        return run;
    }
    ve::InterpBackend::Workspace ws;
    ws.act_bytes = 1ull << 20;
    be->attach(eng->replicas()[0]->st, ws);
    tap->be = be.get();
    tap->va = eng->replicas()[0]->st[0].logits_va;
    tap->n = eng->replicas()[0]->st[0].logits_n;
    vegajet::serve::GenerateRequest rq;
    rq.max_tokens = n_gen;
    const auto res = ex->generate_fn()(rq, [](std::string_view) { return true; });
    if (!res.error.empty()) {
        run.error = "generate: " + res.error + (be->error().empty() ? "" : " / " + be->error());
        return run;
    }
    run.tokens = *rec;
    run.q8 = std::move(*q8);
    run.top = tap->top;
    const auto& st = eng->replicas()[0]->st[0];
    if (st.logits_va && st.logits_n) {
        run.logits.resize(st.logits_n);
        if (!be->download(0, run.logits.data(), st.logits_va, run.logits.size() * 4, nullptr)) run.logits.clear();
    }
    return run;
}

std::string ids(const std::vector<int32_t>& v) {
    std::string s;
    for (int32_t t : v) s += std::to_string(t) + " ";
    return s;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* gguf = std::getenv("VJ_HY4_TINY");
    const char* goldens = std::getenv("VJ_HY4_TINY_GOLDEN");
    if (!gguf || !goldens) {
        std::printf("test_interp_hy4_tiny: SKIP (set VJ_HY4_TINY and VJ_HY4_TINY_GOLDEN)\n");
        return 77;
    }
    std::stringstream gs(goldens);
    std::string gpath;
    while (std::getline(gs, gpath, ':')) {
        std::ifstream in(gpath);
        std::stringstream buf;
        buf << in.rdbuf();
        const std::string j = buf.str();
        const auto prompt = json_ints(j, "prompt_ids");
        const auto want = json_ints(j, "generated_ids");
        check(!prompt.empty() && !want.empty(), "golden read: " + gpath);
        if (prompt.empty() || want.empty()) continue;
        const Run t1 = engine_run(gguf, 1, prompt, static_cast<uint32_t>(want.size()));
        check(t1.error.empty(), "TP=1 generates", t1.error);
        if (!t1.error.empty()) continue;
        const auto margins = golden_margins(gpath);
        const auto first_diff = [](const std::vector<int32_t>& x, const std::vector<int32_t>& y) {
            size_t d = 0;
            while (d < x.size() && d < y.size() && x[d] == y[d]) ++d;
            return d == x.size() && d == y.size() ? std::string::npos : d;
        };
        // TP=1 against llama.cpp: exact, or exact up to one near-tie swap (gap < 0.1 in llama.cpp's own logits).
        const size_t d1 = first_diff(want, t1.tokens);
        std::string why;
        const bool swap1 = d1 != std::string::npos && d1 < margins.size() && d1 < t1.top.size() &&
                           near_tie_swap(margins[d1], t1.top[d1], 0.1f, &why);
        check(d1 == std::string::npos || swap1, "TP=1 greedy tokens equal llama.cpp's (" + gpath + ")",
              "first diff at " + (d1 == std::string::npos ? std::string("-1") : std::to_string(d1)) + " want " + ids(want) +
                  " got " + ids(t1.tokens) + (why.empty() ? "" : "; " + why));
        if (swap1) std::printf("     (first diff at %zu is a near-tie swap: %s)\n", d1, why.c_str());
        // TP=3 against TP=1: the same engine, so a much tighter tie (0.02) and identical logits until any swap.
        const Run t3 = engine_run(gguf, 3, prompt, static_cast<uint32_t>(want.size()));
        check(t3.error.empty(), "TP=3 generates", t3.error);
        if (!t3.error.empty()) continue;
        const size_t d3 = first_diff(t1.tokens, t3.tokens);
        why.clear();
        const bool swap3 = d3 != std::string::npos && d3 < t1.top.size() && d3 < t3.top.size() &&
                           near_tie_swap(t1.top[d3], t3.top[d3], 0.02f, &why);
        std::string flip_why;
        const bool flip3 = d3 != std::string::npos && !swap3 && boundary_flip(t1.q8, t3.q8, &flip_why);
        check(d3 == std::string::npos || swap3 || flip3, "TP=3 reproduces TP=1 tokens",
              "first diff at " + std::to_string(d3) + " got " + ids(t3.tokens) + (why.empty() ? "" : "; " + why) +
                  (flip_why.empty() ? "" : "; " + flip_why));
        if (swap3) std::printf("     (TP=3 first diff at %zu is a near-tie swap: %s)\n", d3, why.c_str());
        if (flip3) std::printf("     (TP=3 first diff at %zu traces to a Q8 rounding-boundary flip: %s)\n", d3, flip_why.c_str());
        // Per-step top-1 logit until the first divergence: TP only reorders sums (plus the rare Q8 code that lands on
        // a rounding boundary), so the values agree closely.
        // Without a rounding-boundary flip the two runs differ only by summation order: 1e-3 on the logits.
        double md = 0;
        const size_t upto = std::min({d3 == std::string::npos ? t1.top.size() : d3 + 1, t1.top.size(), t3.top.size()});
        for (size_t k = 0; k < upto; ++k) md = std::max(md, double(std::abs(t1.top[k][0].second - t3.top[k][0].second)));
        std::string any_flip;
        const bool flipped = boundary_flip(t1.q8, t3.q8, &any_flip);
        check(upto > 0 && (md < 1e-3 || flipped), "TP=3 per-step top-1 logits match TP=1",
              "max |d| " + std::to_string(md) + " over " + std::to_string(upto) + " step(s); " + any_flip);
        std::printf("     TP=3 vs TP=1: max |top-1 logit d| %.6f over %zu step(s)\n", md, upto);
    }
    if (failures) {
        std::printf("test_interp_hy4_tiny: %d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("test_interp_hy4_tiny: all checks passed\n");
    return 0;
}
