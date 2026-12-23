// SPDX-License-Identifier: AGPL-3.0-only
// CPU oracle only. Link the unmodified ggml-quants.c (Strata's ggml tree).
#include "ggml-quants.h"
#define ROW(id, type, block) case id: if (cols%block || bytes!=rows*(cols/block)*sizeof(block_##type)) return 0; \
    dequantize_row_##type(src,dst,rows*cols); return 1
__attribute__((visibility("default"))) int t1_decode(int id, const void *src, float *dst,
                                                     int64_t rows, int64_t cols, int64_t bytes) {
    if (!src || !dst || rows<1 || rows>131072 || cols<1 || cols>32768) return 0;
    switch (id) {
        ROW(8,q8_0,32);
        ROW(13,q5_K,256);
        ROW(16,iq2_xxs,256);
        ROW(17,iq2_xs,256);
        ROW(19,iq1_s,256);
        ROW(22,iq2_s,256);
        ROW(29,iq1_m,256);
        default: return 0;
    }
}
