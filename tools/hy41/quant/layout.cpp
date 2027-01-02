// SPDX-License-Identifier: AGPL-3.0-only
// Compile the actual loader's tensor contracts, not a second hand-coded layer map.
#include "core/hy41_step.hpp"
using namespace vegajet;
using namespace vegajet::hy41;
int main(int argc, char **argv) {
    if (argc == 2) {
        bool table = !strcmp(argv[1], "IQ4_NL");
        if (!table && strcmp(argv[1], "Q8_0")) return 2;
        uint8_t raw[3264];
        float out[kDim];
        unsigned bytes = table ? 54 : sizeof(raw), n = table ? 96 : kDim;
        if (fread(raw, 1, bytes, stdin) != bytes || getchar() != EOF) return 4;
        if (table) decode_engram(raw, out);
        else decode_q8_row(raw, n, out);
        return fwrite(out, sizeof(float), n, stdout) == n ? 0 : 5;
    }
    for (unsigned id = 0; id < unsigned(GgmlType::COUNT); ++id) {
        auto tr = ggml_type_traits(id);
        if (tr.name) printf("type %s %u %u %u %u\n", tr.name, id, tr.block_elems, tr.block_bytes, block_bytes(id));
    }
    for (unsigned l = 0; l < kLayers; ++l) {
        for (auto spec : layer_specs()) {
            if (!applies(spec, l)) continue;
            auto t = expected(spec, l);
            printf("tensor blk.%u.%s %s %u", l, t.name, ggml_type_name(t.fmt), heads(l));
            for (unsigned rank = 0; rank < kCards; ++rank) {
                auto c = cut_of(t, l, rank, kBalanced);
                printf(" %u %u %u %u", c.c0, c.cols, c.rows, c.mats);
            }
            puts("");
        }
    }
}
