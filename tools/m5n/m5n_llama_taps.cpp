// SPDX-License-Identifier: AGPL-3.0-only
// Per-block taps of llama.cpp (PR 35028/35025/35052 applied) in the oracle's layout, to cross-check the oracle:
// mixer_in (attn_norm), streams (l_out), final (result_norm). CPU only.
//   m5n_llama_taps MODEL.gguf OUTDIR 1,2,3,...
#include "llama.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

struct Tap { size_t width = 0; std::vector<float> data; };
static std::map<std::string, Tap> taps;

static bool on_tensor(ggml_tensor * t, bool ask, void *) {
    std::string n = t->name, key;
    const size_t dash = n.rfind('-');
    const std::string base = n.substr(0, dash);
    char tag[8] = "";
    if (dash != std::string::npos) std::snprintf(tag, sizeof tag, "b%02d.", std::atoi(n.c_str() + dash + 1));
    if (base == "attn_norm" && *tag) key = tag + std::string("mixer_in");
    else if (base == "l_out" && *tag) key = tag + std::string("streams");
    else if (n == "result_norm") key = "final";
    if (ask) return !key.empty();
    if (key.empty()) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) { std::fprintf(stderr, "unexpected tensor %s\n", t->name); std::exit(1); }
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
    Tap & tap = taps[key];
    if (base == "l_out") {  // [stream fastest][embd*token] -> per token: stream 0 | 1 | 2
        const size_t s = t->ne[0], d = 3072, T = t->ne[1] / d;
        std::vector<float> o(v.size());
        for (size_t p = 0; p < T; ++p)
            for (size_t e = 0; e < d; ++e)
                for (size_t k = 0; k < s; ++k) o[(p * s + k) * d + e] = v[(p * d + e) * s + k];
        v.swap(o);
        tap.width = s * d;
    } else {
        tap.width = t->ne[0];
    }
    tap.data.insert(tap.data.end(), v.begin(), v.end());
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 4) return std::fprintf(stderr, "usage: m5n_llama_taps MODEL.gguf OUTDIR ids\n"), 2;
    std::vector<llama_token> ids;
    std::stringstream in(argv[3]);
    for (std::string part; std::getline(in, part, ',');) ids.push_back(std::stoi(part));
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;  // no repacked copies: tensors stay in the file mapping
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 256;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.cb_eval = on_tensor;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    llama_batch batch = llama_batch_get_one(ids.data(), int(ids.size()));
    if (llama_decode(ctx, batch)) return std::fprintf(stderr, "decode failed\n"), 1;
    mkdir(argv[2], 0755);
    for (const auto & [name, t] : taps) {
        std::ofstream f(std::string(argv[2]) + "/" + name + ".npy", std::ios::binary);
        std::string h = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(t.data.size() / t.width) +
                        ", " + std::to_string(t.width) + "), }";
        while ((10 + h.size() + 1) % 64) h += ' ';
        h += '\n';
        const uint16_t n = uint16_t(h.size());
        f.write("\x93NUMPY\x01\x00", 8);
        f.write(reinterpret_cast<const char *>(&n), 2);
        f.write(h.data(), h.size());
        f.write(reinterpret_cast<const char *>(t.data.data()), t.data.size() * 4);
    }
    std::printf("%zu taps written\n", taps.size());
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
