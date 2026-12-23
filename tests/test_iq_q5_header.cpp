// SPDX-License-Identifier: AGPL-3.0-only
// Link with ggml-quants.c. Compare every weight, not just projected sums.
#include "ops/kernels/vj_ds41_iq1m_q5_header.hpp"
#include "ggml-quants.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
using namespace vegajet::ds41_iq1m_dense_abi;
int main() {
    static_assert(sizeof(block_q5_K) == 176 && sizeof(Q5Header) == 16);
    std::mt19937 rng(1214);
    double err = 0, norm = 0;
    for (unsigned r = 0; r < 8192; ++r) {
        block_q5_K b;
        auto bytes = reinterpret_cast<unsigned char*>(&b);
        for (unsigned i = 0; i < sizeof(b); ++i) bytes[i] = rng();
        for (unsigned i : {1u,3u}) bytes[i] = 0x20 + (rng() % 24);
        float golden[256];
        dequantize_row_q5_K(&b, golden, 256);
        Q5Header h;
        std::memcpy(&h, bytes, 16);
        double ref = 0;
        float got[32]{};
        for (unsigned t = 0; t < 32; ++t) {
            const unsigned ib = t / 4;
            const auto f = q5_factors(h, ib);
            float sx = 0, dot = 0;
            for (unsigned j = 0; j < 8; ++j) {
                const unsigned k = (8*t+j)%32;
                const unsigned lo = (bytes[48+32*(ib/2)+k] >> (4*(ib&1))) & 15;
                const unsigned q = lo | (((bytes[16+k] >> ib)&1) << 4);
                const float weight = f.scale*q - f.minimum;
                assert(!std::memcmp(&weight, golden+8*t+j, 4));
                const float x = (int(rng()%2049)-1024)/1024.f;
                dot = std::fma(float(q), x, dot);
                sx += x;
                ref += double(x)*golden[8*t+j];
            }
            got[t] = std::fma(f.scale, dot, -f.minimum*sx);
        }
        for (unsigned i = 16; i; i >>= 1)
            for (unsigned j = 0; j < i; ++j) got[j] += got[j+i];
        err += (ref-got[0])*(ref-got[0]);
        norm += ref*ref;
    }
    assert(std::sqrt(err/norm) < 1e-6);
    std::printf("MEASURED PASS ggml Q5_K bitwise=%u dot_rel=%.3g\n",8192*256,std::sqrt(err/norm));
}
