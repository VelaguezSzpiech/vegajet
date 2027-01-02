// SPDX-License-Identifier: AGPL-3.0-only
// One bounded row, binary stdin -> fp32 stdout. Never pass a partial block to GGML.
#include "ggml-quants.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define ROW(name, id, type, width) \
    if (!strcmp(argv[1], #name)) { \
        if (atoi(argv[2]) != GGML_TYPE_##id || atoi(argv[3]) != width || \
            atoi(argv[4]) != (int)sizeof(block_##type)) return 3; \
        if (bytes % sizeof(block_##type)) return 4; \
        size_t n = bytes / sizeof(block_##type) * width; \
        dequantize_row_##type(src, dst, n); \
        return fwrite(dst, sizeof(float), n, stdout) == n ? 0 : 5; \
    }

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    // malloc supplies alignment and storage without a declared effective type.
    void *src = malloc(8193);
    float *dst = malloc(8192 * 8 * sizeof(float));
    if (!src || !dst) return 6;
    size_t bytes = fread(src, 1, 8193, stdin);
    if (!bytes || bytes > 8192 || ferror(stdin)) return 4;
    if (!strcmp(argv[1], "BF16")) {
        if (atoi(argv[2]) != GGML_TYPE_BF16 || atoi(argv[3]) != 1 || atoi(argv[4]) != sizeof(ggml_bf16_t)) return 3;
        if (bytes % 2) return 4;
        ggml_bf16_to_fp32_row(src, dst, bytes/2);
        return fwrite(dst, sizeof(float), bytes/2, stdout) == bytes/2 ? 0 : 5;
    }
    ROW(Q1_0, Q1_0, q1_0, QK1_0)
    ROW(Q2_K, Q2_K, q2_K, QK_K)
    ROW(Q3_K, Q3_K, q3_K, QK_K)
    ROW(Q4_K, Q4_K, q4_K, QK_K)
    ROW(Q5_K, Q5_K, q5_K, QK_K)
    ROW(Q8_0, Q8_0, q8_0, QK8_0)
    ROW(IQ2_XS, IQ2_XS, iq2_xs, QK_K)
    ROW(IQ2_XXS, IQ2_XXS, iq2_xxs, QK_K)
    ROW(IQ2_S, IQ2_S, iq2_s, QK_K)
    ROW(IQ3_S, IQ3_S, iq3_s, QK_K)
    ROW(IQ3_XXS, IQ3_XXS, iq3_xxs, QK_K)
    ROW(IQ4_XS, IQ4_XS, iq4_xs, QK_K)
    ROW(IQ4_NL, IQ4_NL, iq4_nl, QK4_NL)
    return 2;
}
