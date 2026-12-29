// SPDX-License-Identifier: AGPL-3.0-only
// m5n_plan MODEL.gguf : check the GGUF against the model description and print the TP=3 plan totals.
//   g++ -O2 -std=c++17 -I. tools/m5n/m5n_plan.cpp core/gguf_reader.cpp -o m5n_plan
#include "core/m5n_model.hpp"

#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: m5n_plan MODEL.gguf\n");
        return 2;
    }
    vegajet::GgufFile g;
    if (!g.open(argv[1])) {
        std::fprintf(stderr, "%s\n", g.error().c_str());
        return 1;
    }
    const auto plan = vegajet::m5n::make_plan(g);
    if (!plan.ok()) {
        std::fprintf(stderr, "plan error: %s\n", plan.error.c_str());
        return 1;
    }
    size_t rep = 0;
    for (const auto& t : plan.tensors) rep += t.axis < 0;
    std::printf("tensors %zu (split %zu, replicated %zu)\n", plan.tensors.size(), plan.tensors.size() - rep, rep);
    std::printf("replicated %.3f GiB on every rank\n", plan.replicated_bytes / 1073741824.0);
    for (unsigned r = 0; r < vegajet::m5n::kRanks; ++r)
        std::printf("rank %u weights %.3f GiB (GGUF encoding, MTP included)\n", r, plan.weight_bytes[r] / 1073741824.0);
    return 0;
}
