// SPDX-License-Identifier: AGPL-3.0-only
// vj_qwen4exp_ref: greedy decode with the Qwen4Exp CPU reference, for token parity against llama.cpp.
//   vj_qwen4exp_ref <model-00001-of-N.GGUF> --tokens 1,2,3 [--n 32] [--threads N] [--top 5] [--kv f32|f16]
//                   [--mtp] [--json-out FILE]
// Prints one line per generated token (id + top-k logits) and, with --json-out, a JSON document with the prompt,
// the generated ids and the per-step top-k for tools/qwen4exp_parity.py.
#include "models/qwen4exp/qwen4exp_ref.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using vegajet::qwen4exp::Qwen4ExpRef;
using vegajet::qwen4exp::RefOptions;

namespace {
std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ','))
        if (!item.empty()) out.push_back(static_cast<int32_t>(std::strtol(item.c_str(), nullptr, 10)));
    return out;
}
std::vector<int> topk(const std::vector<float>& v, int k) {
    std::vector<int> idx(v.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });
    idx.resize(static_cast<size_t>(k));
    return idx;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.GGUF> --tokens ID,ID,... [--n 32] [--threads N] [--top 5] "
                             "[--kv f32|f16] [--mtp] [--json-out FILE]\n", argv[0]);
        return 2;
    }
    std::string model = argv[1], json_out;
    std::vector<int32_t> prompt;
    int n_gen = 32, top = 5;
    bool mtp = false;
    RefOptions opt;
    for (int i = 2; i < argc; ++i) {
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", argv[i]); std::exit(2); }
            return argv[++i];
        };
        const std::string a = argv[i];
        if (a == "--tokens") prompt = parse_ids(next());
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--threads") opt.threads = std::atoi(next().c_str());
        else if (a == "--top") top = std::max(1, std::atoi(next().c_str()));
        else if (a == "--kv") opt.kv_f16 = next() != "f32";
        else if (a == "--mtp") mtp = true;
        else if (a == "--emulate-ggml-cpu") opt.emulate_ggml_cpu = true;
        else if (a == "--gpu-q8") opt.gpu_q8 = true;  // mirror the gfx906 DP4A path (q8 weights + activations)
        else if (a == "--json-out") json_out = next();
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (prompt.empty()) { std::fprintf(stderr, "--tokens is required\n"); return 2; }
    opt.load_mtp = mtp;

    Qwen4ExpRef ref;
    const auto t_open = std::chrono::steady_clock::now();
    if (!ref.open(model, opt)) { std::fprintf(stderr, "open failed: %s\n", ref.error().c_str()); return 1; }
    const auto& hp = ref.hparams();
    std::fprintf(stderr, "[ref] qwen4exp: %d+%d layers, n_embd %d, hc %d, vocab %d, experts %d/%d, kpool %d, PLE layer %d\n",
                 hp.n_layer, hp.n_layer_all - hp.n_layer, hp.n_embd, hp.hc, hp.n_vocab, hp.n_expert_used, hp.n_expert,
                 hp.kpool, hp.ple_layer);

    std::vector<int32_t> gen;
    std::vector<std::vector<std::pair<int, float>>> tops;
    std::vector<int> mtp_draft;  // MTP prediction for the token after each generated one
    int mtp_hits = 0;
    const std::vector<float>* logits = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < prompt.size(); ++i) logits = &ref.step(prompt[i]);
    const auto t1 = std::chrono::steady_clock::now();
    for (int s = 0; s < n_gen; ++s) {
        const std::vector<int> tk = topk(*logits, top);
        std::vector<std::pair<int, float>> row;
        for (int id : tk) row.emplace_back(id, (*logits)[id]);
        tops.push_back(row);
        const int32_t next = tk[0];
        gen.push_back(next);
        std::printf("%3d %7d", s, next);
        for (auto& pr : row) std::printf("  %d:%.4f", pr.first, pr.second);
        if (mtp && ref.has_mtp()) {
            if (!mtp_draft.empty() && mtp_draft.back() == next) ++mtp_hits;
            const std::vector<float>& ml = ref.mtp_step(next);
            mtp_draft.push_back(topk(ml, 1)[0]);
            std::printf("  mtp->%d", mtp_draft.back());
        }
        std::printf("\n");
        std::fflush(stdout);
        if (s + 1 < n_gen) logits = &ref.step(next);
    }
    const auto t2 = std::chrono::steady_clock::now();
    const double load_s = std::chrono::duration<double>(t0 - t_open).count();
    const double pp_s = std::chrono::duration<double>(t1 - t0).count();
    const double tg_s = std::chrono::duration<double>(t2 - t1).count();
    std::fprintf(stderr, "[ref] open %.1fs, prompt %zu tok in %.1fs, %d gen in %.1fs (%.2f tok/s)\n", load_s,
                 prompt.size(), pp_s, n_gen, tg_s, n_gen / std::max(tg_s, 1e-9));
    if (mtp && n_gen > 1)
        std::fprintf(stderr, "[ref] MTP draft accepted %d/%d\n", mtp_hits, n_gen - 1);

    if (!json_out.empty()) {
        FILE* f = std::fopen(json_out.c_str(), "w");
        if (!f) { std::perror(json_out.c_str()); return 1; }
        std::fprintf(f, "{\"engine\":\"vegajet-qwen4exp-ref\",\"kv\":\"%s\",\"prompt\":[", opt.kv_f16 ? "f16" : "f32");
        for (size_t i = 0; i < prompt.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", prompt[i]);
        std::fprintf(f, "],\"tokens\":[");
        for (size_t i = 0; i < gen.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", gen[i]);
        std::fprintf(f, "],\"top\":[");
        for (size_t i = 0; i < tops.size(); ++i) {
            std::fprintf(f, "%s[", i ? "," : "");
            for (size_t j = 0; j < tops[i].size(); ++j)
                std::fprintf(f, "%s[%d,%.6f]", j ? "," : "", tops[i][j].first, tops[i][j].second);
            std::fprintf(f, "]");
        }
        std::fprintf(f, "],\"tg_tok_s\":%.4f}\n", n_gen / std::max(tg_s, 1e-9));
        std::fclose(f);
    }
    return 0;
}
