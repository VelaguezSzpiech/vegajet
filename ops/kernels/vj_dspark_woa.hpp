#pragma once
#include <stdint.h>

// The VM arena can reuse gaps between rows. Never infer a batch stride.
struct VjDsparkWoa {
    uint64_t x[5], y[5], weights;
    uint32_t rows, dg, queries, reserved;
};
static_assert(sizeof(VjDsparkWoa) == 104);
